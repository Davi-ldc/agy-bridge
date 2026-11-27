//! Anthropic-compatible HTTP/1.1 server backed by the official `agy acp` binary.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use http::{Method, Request, Response, StatusCode, Version, header};
use http_body_util::{BodyExt, LengthLimitError, Limited};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, oneshot};

use crate::acp::AcpClient;
use crate::anthropic::{BridgeBody, error_response, estimate_tokens, json_response};
use crate::broker::ToolBroker;
use crate::config::{
    Config, constant_time_eq, is_loopback_address, is_loopback_origin_header,
    validate_loopback_host_header,
};
use crate::router::SessionRouter;
use crate::store::SessionStore;

const MAX_BODY_BYTES: usize = 50 * 1024 * 1024;
const MAX_CONNS: usize = 512;

pub struct BridgeServer {
    pub host: String,
    pub port: u16,
    pub acp: Arc<AcpClient>,
    pub broker: Arc<ToolBroker>,
    pub router: Arc<SessionRouter>,
    shutting_down: Arc<AtomicBool>,
    accept_stop_tx: Mutex<Option<oneshot::Sender<()>>>,
    drain_tx: Mutex<Option<oneshot::Sender<()>>>,
    server_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl BridgeServer {
    pub async fn start(config: Config) -> Result<Self, String> {
        let loopback_only = is_loopback_address(&config.host);
        if !loopback_only && config.auth_token.is_empty() {
            return Err(
                "AGY_BRIDGE_TOKEN is required when binding to a non-loopback host".to_string(),
            );
        }

        let acp = AcpClient::new(config.agy_bin.clone(), config.sandbox_cwd.clone());
        let broker = ToolBroker::start()
            .await
            .map_err(|e| format!("failed to start internal MCP tool broker: {e}"))?;
        let store = SessionStore::new(
            config.session_store_path.clone(),
            config.max_persisted_sessions,
            config.persist_ttl_ms,
            config.store_flush_ms,
        );
        let router = SessionRouter::new(
            config.clone(),
            Arc::clone(&acp),
            Arc::clone(&broker),
            store,
        );

        let bind_addr = if config.host.contains(':') && !config.host.starts_with('[') {
            format!("[{}]:{}", config.host, config.port)
        } else {
            format!("{}:{}", config.host, config.port)
        };
        let listener = TcpListener::bind(&bind_addr)
            .await
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        let actual_port = listener
            .local_addr()
            .map_err(|e| format!("local_addr failed: {e}"))?
            .port();

        if config.prewarm {
            acp.prewarm();
        }

        let shutting_down = Arc::new(AtomicBool::new(false));
        let (accept_stop_tx, mut accept_stop_rx) = oneshot::channel::<()>();
        let (drain_tx, drain_rx) = oneshot::channel::<()>();
        let acp_loop = Arc::clone(&acp);
        let router_loop = Arc::clone(&router);
        let shutting_down_loop = Arc::clone(&shutting_down);
        let auth_token = Arc::new(config.auth_token.clone());
        let conn_sem = Arc::new(Semaphore::new(MAX_CONNS));

        let handle = tokio::spawn(async move {
            let mut conn_tasks: Vec<tokio::task::JoinHandle<()>> = Vec::new();
            loop {
                tokio::select! {
                    _ = &mut accept_stop_rx => {
                        // Drop listener immediately so no new connections arrive while active responses flush.
                        drop(listener);
                        break;
                    }
                    accepted = listener.accept() => {
                        let (stream, _addr): (_, SocketAddr) = match accepted {
                            Ok(pair) => pair,
                            Err(err) => {
                                eprintln!("[server] accept error: {err}");
                                tokio::time::sleep(Duration::from_millis(50)).await;
                                continue;
                            }
                        };
                        let Ok(permit) = Arc::clone(&conn_sem).try_acquire_owned() else {
                            drop(stream);
                            continue;
                        };
                        let _ = stream.set_nodelay(true);
                        let acp_c = Arc::clone(&acp_loop);
                        let router_c = Arc::clone(&router_loop);
                        let token_c = Arc::clone(&auth_token);
                        let sd_c = Arc::clone(&shutting_down_loop);
                        conn_tasks.retain(|h| !h.is_finished());
                        let task = tokio::spawn(async move {
                            let _permit = permit;
                            let io = TokioIo::new(stream);
                            let service = service_fn(move |req: Request<Incoming>| {
                                let acp_r = Arc::clone(&acp_c);
                                let router_r = Arc::clone(&router_c);
                                let token_r = Arc::clone(&token_c);
                                let sd_r = Arc::clone(&sd_c);
                                async move {
                                    Ok::<_, Infallible>(
                                        handle_request(req, acp_r, router_r, sd_r, loopback_only, &token_r)
                                            .await,
                                    )
                                }
                            });
                            if let Err(err) = http1::Builder::new()
                                .timer(TokioTimer::new())
                                .header_read_timeout(Duration::from_secs(60))
                                .keep_alive(true)
                                .serve_connection(io, service)
                                .await
                            {
                                let msg = err.to_string();
                                if !msg.contains("connection closed")
                                    && !msg.contains("broken pipe")
                                    && !msg.contains("reset by peer")
                                    && !msg.contains("incomplete message")
                                {
                                    eprintln!("[server] conn error: {msg}");
                                }
                            }
                        });
                        conn_tasks.push(task);
                    }
                }
            }

            // Wait for router.shutdown() signal, then give active writers up to 150ms to flush 503/error frames.
            let _ = drain_rx.await;
            let deadline = tokio::time::Instant::now() + Duration::from_millis(150);
            for h in &conn_tasks {
                if !h.is_finished() && tokio::time::Instant::now() < deadline {
                    tokio::time::sleep(Duration::from_millis(15)).await;
                }
            }
            for h in conn_tasks {
                h.abort();
            }
        });

        Ok(Self {
            host: config.host,
            port: actual_port,
            acp,
            broker,
            router,
            shutting_down,
            accept_stop_tx: Mutex::new(Some(accept_stop_tx)),
            drain_tx: Mutex::new(Some(drain_tx)),
            server_task: Mutex::new(Some(handle)),
        })
    }

    pub async fn close(&self) {
        // 1. Immediately mark shutting down so /health and /v1/models return 503 and stop accepting new sockets.
        self.shutting_down.store(true, Ordering::Release);
        if let Some(tx) = self.accept_stop_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        // 2. Tear down active sessions (queueing SSE error / 503 frames) and cleanly flush SessionStore.
        self.router.shutdown().await;
        // 3. Let active connections briefly flush queued responses before aborting stragglers.
        if let Some(tx) = self.drain_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let task = self.server_task.lock().unwrap().take();
        if let Some(h) = task {
            let _ = h.await;
        }
        // 4. Gracefully terminate agy acp (SIGTERM -> 2s grace -> SIGKILL), then stop internal MCP broker.
        self.acp.shutdown().await;
        self.broker.shutdown().await;
    }
}

fn check_auth(req: &Request<Incoming>, auth_token: &str) -> bool {
    if auth_token.is_empty() {
        return true;
    }
    let expected = auth_token.as_bytes();
    if let Some(val) = req.headers().get("x-api-key").and_then(|v| v.to_str().ok()) {
        if constant_time_eq(val.as_bytes(), expected) {
            return true;
        }
    }
    if let Some(auth) = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if let Some(bearer) = auth.strip_prefix("Bearer ") {
            if constant_time_eq(bearer.as_bytes(), expected) {
                return true;
            }
        }
    }
    false
}

fn check_json_content_type(req: &Request<Incoming>) -> Result<(), (StatusCode, &'static str, String)> {
    let Some(ct) = req.headers().get(header::CONTENT_TYPE) else {
        return Ok(());
    };
    let Ok(ct_str) = ct.to_str() else {
        return Err((
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            "Content-Type must be application/json".to_string(),
        ));
    };
    let media_type = ct_str.split(';').next().unwrap_or("").trim();
    if media_type.eq_ignore_ascii_case("application/json")
        || media_type.to_ascii_lowercase().ends_with("+json")
    {
        Ok(())
    } else {
        Err((
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            "Content-Type must be application/json".to_string(),
        ))
    }
}

async fn read_json_object(req: Request<Incoming>) -> Result<Value, (StatusCode, &'static str, String)> {
    check_json_content_type(&req)?;
    let limited = Limited::new(req.into_body(), MAX_BODY_BYTES);
    let bytes = match tokio::time::timeout(Duration::from_secs(120), limited.collect()).await {
        Ok(Ok(collected)) => collected.to_bytes(),
        Ok(Err(err)) => {
            if err.downcast_ref::<LengthLimitError>().is_some() {
                return Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "invalid_request_error",
                    "Request body too large".to_string(),
                ));
            }
            return Err((
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "Failed to read request body".to_string(),
            ));
        }
        Err(_) => {
            return Err((
                StatusCode::REQUEST_TIMEOUT,
                "invalid_request_error",
                "Request body read timed out".to_string(),
            ));
        }
    };

    if bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(json!({}));
    }
    let parsed: Value = serde_json::from_slice(&bytes).map_err(|_| {
        (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Invalid JSON request body".to_string(),
        )
    })?;
    if !parsed.is_object() {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Request body must be a JSON object".to_string(),
        ));
    }
    Ok(parsed)
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h1), Some(h2)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((h1 << 4) | h2);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

async fn handle_request(
    req: Request<Incoming>,
    acp: Arc<AcpClient>,
    router: Arc<SessionRouter>,
    shutting_down: Arc<AtomicBool>,
    loopback_only: bool,
    auth_token: &str,
) -> Response<BridgeBody> {
    if loopback_only {
        let is_http11 = req.version() == Version::HTTP_11;
        if !validate_loopback_host_header(req.headers().get(header::HOST), is_http11) {
            return error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                "Forbidden Host header",
            );
        }
        if !is_loopback_origin_header(req.headers().get(header::ORIGIN)) {
            return error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                "Forbidden Origin header",
            );
        }
        if req
            .headers()
            .get("sec-fetch-site")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.eq_ignore_ascii_case("cross-site"))
        {
            return error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                "Cross-site browser requests are forbidden",
            );
        }
    }

    if shutting_down.load(Ordering::Acquire) {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "Bridge is shutting down",
        );
    }

    let method = req.method().clone();
    let url_path = req.uri().path().to_string();

    if method == Method::GET && url_path == "/health" {
        let mut stats = router.stats_json();
        if let Some(obj) = stats.as_object_mut() {
            obj.insert("status".into(), Value::String("ok".into()));
            obj.insert("backend".into(), Value::String("agy-acp".into()));
            obj.insert("pid".into(), Value::from(std::process::id()));
        }
        return json_response(StatusCode::OK, &stats);
    }

    if !check_auth(&req, auth_token) {
        return error_response(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Invalid API key",
        );
    }

    if method == Method::GET && url_path == "/v1/models" {
        return match acp.list_models().await {
            Ok(models) => {
                let data: Vec<Value> = models
                    .iter()
                    .map(|m| {
                        json!({
                            "id": m.model_id,
                            "type": "model",
                            "display_name": m.name.as_deref().unwrap_or(&m.model_id),
                            "created_at": "2026-01-01T00:00:00Z",
                        })
                    })
                    .collect();
                let first_id = data.first().and_then(|d| d.get("id")).cloned().unwrap_or(Value::Null);
                let last_id = data.last().and_then(|d| d.get("id")).cloned().unwrap_or(Value::Null);
                json_response(
                    StatusCode::OK,
                    &json!({
                        "object": "list",
                        "data": data,
                        "has_more": false,
                        "first_id": first_id,
                        "last_id": last_id,
                    }),
                )
            }
            Err(err) => {
                eprintln!("[server] /v1/models error: {err}");
                error_response(StatusCode::BAD_GATEWAY, "api_error", &err.message)
            }
        };
    }

    if method == Method::GET {
        if let Some(raw_id) = url_path.strip_prefix("/v1/models/") {
            if !raw_id.is_empty() && !raw_id.contains('/') {
                let wanted = percent_decode(raw_id);
                return match acp.list_models().await {
                    Ok(models) => match models.iter().find(|m| m.model_id == wanted) {
                        Some(found) => json_response(
                            StatusCode::OK,
                            &json!({
                                "id": found.model_id,
                                "type": "model",
                                "display_name": found.name.as_deref().unwrap_or(&found.model_id),
                                "created_at": "2026-01-01T00:00:00Z",
                            }),
                        ),
                        None => error_response(
                            StatusCode::NOT_FOUND,
                            "not_found_error",
                            &format!("Model not found: {wanted}"),
                        ),
                    },
                    Err(err) => error_response(StatusCode::BAD_GATEWAY, "api_error", &err.message),
                };
            }
        }
    }

    if method == Method::POST && url_path == "/v1/messages/count_tokens" {
        return match read_json_object(req).await {
            Ok(body) => json_response(StatusCode::OK, &json!({ "input_tokens": estimate_tokens(&body) })),
            Err((status, etype, msg)) => error_response(status, etype, &msg),
        };
    }

    if method == Method::POST && url_path == "/v1/messages" {
        let body = match read_json_object(req).await {
            Ok(b) => b,
            Err((status, etype, msg)) => return error_response(status, etype, &msg),
        };
        let has_messages = body
            .get("messages")
            .and_then(Value::as_array)
            .map(|a| !a.is_empty())
            .unwrap_or(false);
        if !has_messages {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "messages is required and must be a non-empty array",
            );
        }
        return router.handle_message(body).await;
    }

    error_response(
        StatusCode::NOT_FOUND,
        "not_found_error",
        &format!("Not found: {url_path}"),
    )
}
