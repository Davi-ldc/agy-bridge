//! Ephemeral loopback-only Streamable HTTP MCP server for `agy acp`.
//! Each bridge session registers its exact Claude Code tools under `/mcp/<secretBridgeId>`.
//! When `agy` calls `tools/call`, the broker suspends the HTTP response on a `oneshot` channel
//! and yields the tool call to the session router (Suspend-and-Yield).

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use http::{Method, Request, Response, StatusCode, Version, header};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, oneshot};

use crate::anthropic::{
    TrailingToolResult, anthropic_tool_to_mcp, make_tool_use_id, tool_result_to_mcp_content,
};
use crate::config::validate_loopback_host_header;

const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
const MAX_MCP_BODY_BYTES: usize = 10 * 1024 * 1024;
const MAX_MCP_CONNS: usize = 256;

#[derive(Debug, Clone)]
pub struct BrokerToolCall {
    pub id: String,
    pub name: String,
    pub input: Value,
}

#[derive(Debug, Clone)]
pub struct McpToolResult {
    pub is_error: bool,
    pub content: Vec<Value>,
}

impl McpToolResult {
    fn to_json(&self) -> Value {
        json!({
            "isError": self.is_error,
            "content": self.content,
        })
    }
}

pub type ToolCallHandler = Arc<dyn Fn(BrokerToolCall) + Send + Sync + 'static>;

struct PendingTool {
    tx: oneshot::Sender<Option<McpToolResult>>,
}

struct BrokerSession {
    mcp_name: String,
    tools: Vec<Value>,
    tool_names: HashSet<String>,
    on_tool_call: ToolCallHandler,
    pending: HashMap<String, PendingTool>,
}

struct BrokerState {
    sessions: HashMap<String, BrokerSession>,
    pending_by_tool_use_id: HashMap<String, String>,
}

pub struct ToolBroker {
    port: u16,
    state: Arc<Mutex<BrokerState>>,
    shutdown_tx: Mutex<Option<oneshot::Sender<()>>>,
    server_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl ToolBroker {
    pub async fn start() -> Result<Arc<Self>, std::io::Error> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let state = Arc::new(Mutex::new(BrokerState {
            sessions: HashMap::new(),
            pending_by_tool_use_id: HashMap::new(),
        }));
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        let broker = Arc::new(Self {
            port,
            state: Arc::clone(&state),
            shutdown_tx: Mutex::new(Some(shutdown_tx)),
            server_task: Mutex::new(None),
        });

        let state_for_loop = Arc::clone(&state);
        let conn_sem = Arc::new(Semaphore::new(MAX_MCP_CONNS));
        let handle = tokio::spawn(async move {
            let mut conn_tasks: Vec<tokio::task::JoinHandle<()>> = Vec::new();
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => {
                        for h in conn_tasks {
                            h.abort();
                        }
                        break;
                    }
                    accepted = listener.accept() => {
                        let (stream, _addr): (_, SocketAddr) = match accepted {
                            Ok(pair) => pair,
                            Err(err) => {
                                eprintln!("[tool-broker] accept error: {err}");
                                tokio::time::sleep(Duration::from_millis(50)).await;
                                continue;
                            }
                        };
                        let Ok(permit) = Arc::clone(&conn_sem).try_acquire_owned() else {
                            drop(stream);
                            continue;
                        };
                        let _ = stream.set_nodelay(true);
                        let state_conn = Arc::clone(&state_for_loop);
                        conn_tasks.retain(|h| !h.is_finished());
                        let task = tokio::spawn(async move {
                            let _permit = permit;
                            let io = TokioIo::new(stream);
                            let service = service_fn(move |req: Request<Incoming>| {
                                let st = Arc::clone(&state_conn);
                                async move {
                                    Ok::<_, Infallible>(handle_mcp_http(req, st).await)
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
                                    eprintln!("[tool-broker] conn error: {msg}");
                                }
                            }
                        });
                        conn_tasks.push(task);
                    }
                }
            }
        });

        *broker.server_task.lock().unwrap() = Some(handle);
        Ok(broker)
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn register_session(
        &self,
        bridge_id: &str,
        anthropic_tools: &[Value],
        mcp_name: &str,
        on_tool_call: ToolCallHandler,
    ) -> String {
        let mcp_tools: Vec<Value> = anthropic_tools.iter().map(anthropic_tool_to_mcp).collect();
        let tool_names: HashSet<String> = mcp_tools
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str).map(String::from))
            .collect();

        let mut g = self.state.lock().unwrap();
        g.sessions.insert(
            bridge_id.to_string(),
            BrokerSession {
                mcp_name: mcp_name.to_string(),
                tools: mcp_tools,
                tool_names,
                on_tool_call,
                pending: HashMap::new(),
            },
        );
        format!("http://127.0.0.1:{}/mcp/{bridge_id}", self.port)
    }

    pub fn update_session_tools(&self, bridge_id: &str, anthropic_tools: &[Value]) {
        let mcp_tools: Vec<Value> = anthropic_tools.iter().map(anthropic_tool_to_mcp).collect();
        let tool_names: HashSet<String> = mcp_tools
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str).map(String::from))
            .collect();

        let mut g = self.state.lock().unwrap();
        if let Some(sess) = g.sessions.get_mut(bridge_id) {
            sess.tools = mcp_tools;
            sess.tool_names = tool_names;
        }
    }

    pub fn unregister_session(&self, bridge_id: &str, reason: &str) {
        let pending_senders: Vec<oneshot::Sender<Option<McpToolResult>>> = {
            let mut g = self.state.lock().unwrap();
            let Some(sess) = g.sessions.remove(bridge_id) else {
                return;
            };
            let mut out = Vec::with_capacity(sess.pending.len());
            for (tid, entry) in sess.pending {
                g.pending_by_tool_use_id.remove(&tid);
                out.push(entry.tx);
            }
            out
        };

        for tx in pending_senders {
            let _ = tx.send(Some(McpToolResult {
                is_error: true,
                content: vec![json!({ "type": "text", "text": reason })],
            }));
        }
    }

    pub fn find_session_by_tool_use_ids(&self, tool_use_ids: &[String]) -> Option<String> {
        let g = self.state.lock().unwrap();
        for tid in tool_use_ids {
            if let Some(bid) = g.pending_by_tool_use_id.get(tid) {
                return Some(bid.clone());
            }
        }
        None
    }

    pub fn has_matching_pending_tool(&self, bridge_id: &str, tool_use_ids: &[String]) -> bool {
        let g = self.state.lock().unwrap();
        let Some(sess) = g.sessions.get(bridge_id) else {
            return false;
        };
        tool_use_ids.iter().any(|id| sess.pending.contains_key(id))
    }

    pub fn resolve_batch_results(
        &self,
        bridge_id: &str,
        yielded_ids: &HashSet<String>,
        tool_results: &[TrailingToolResult],
        extra_user_text: &str,
    ) -> usize {
        let mut deliveries: Vec<(oneshot::Sender<Option<McpToolResult>>, McpToolResult)> = Vec::new();
        let resolved_count;
        {
            let mut g = self.state.lock().unwrap();
            if !g.sessions.contains_key(bridge_id) {
                return 0;
            }
            let matched_indices: Vec<usize> = {
                let sess = g.sessions.get(bridge_id).unwrap();
                tool_results
                    .iter()
                    .enumerate()
                    .filter(|(_, tr)| sess.pending.contains_key(&tr.tool_use_id))
                    .map(|(i, _)| i)
                    .collect()
            };
            let mut resolved_ids = HashSet::with_capacity(matched_indices.len());

            for (pos, &idx) in matched_indices.iter().enumerate() {
                let tr = &tool_results[idx];
                let entry = {
                    let sess = g.sessions.get_mut(bridge_id).unwrap();
                    sess.pending.remove(&tr.tool_use_id)
                };
                if let Some(entry) = entry {
                    g.pending_by_tool_use_id.remove(&tr.tool_use_id);
                    resolved_ids.insert(tr.tool_use_id.clone());
                    let mut content = tool_result_to_mcp_content(tr.content.as_ref());
                    if pos + 1 == matched_indices.len() && !extra_user_text.is_empty() {
                        content.push(json!({ "type": "text", "text": extra_user_text }));
                    }
                    deliveries.push((
                        entry.tx,
                        McpToolResult {
                            is_error: tr.is_error,
                            content,
                        },
                    ));
                }
            }

            for yid in yielded_ids {
                if resolved_ids.contains(yid) {
                    continue;
                }
                let entry = {
                    let sess = g.sessions.get_mut(bridge_id).unwrap();
                    sess.pending.remove(yid)
                };
                if let Some(entry) = entry {
                    g.pending_by_tool_use_id.remove(yid);
                    deliveries.push((
                        entry.tx,
                        McpToolResult {
                            is_error: true,
                            content: vec![json!({ "type": "text", "text": "Tool result omitted by client" })],
                        },
                    ));
                }
            }
            resolved_count = resolved_ids.len();
        }

        for (tx, res) in deliveries {
            let _ = tx.send(Some(res));
        }
        resolved_count
    }

    pub fn reject_pending_tools(&self, bridge_id: &str, reason: &str) {
        let senders: Vec<oneshot::Sender<Option<McpToolResult>>> = {
            let mut g = self.state.lock().unwrap();
            let mut out = Vec::new();
            let drained: Vec<(String, PendingTool)> = match g.sessions.get_mut(bridge_id) {
                Some(sess) => sess.pending.drain().collect(),
                None => return,
            };
            for (tid, entry) in drained {
                g.pending_by_tool_use_id.remove(&tid);
                out.push(entry.tx);
            }
            out
        };
        for tx in senders {
            let _ = tx.send(Some(McpToolResult {
                is_error: true,
                content: vec![json!({ "type": "text", "text": reason })],
            }));
        }
    }

    pub async fn shutdown(&self) {
        let all_ids: Vec<String> = {
            let g = self.state.lock().unwrap();
            g.sessions.keys().cloned().collect()
        };
        for bid in all_ids {
            self.unregister_session(&bid, "Bridge shutting down");
        }
        if let Some(tx) = self.shutdown_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let handle = self.server_task.lock().unwrap().take();
        if let Some(h) = handle {
            let _ = h.await;
        }
    }
}

struct PendingDropGuard {
    state: Arc<Mutex<BrokerState>>,
    bridge_id: String,
    tool_use_id: String,
    active: bool,
}

impl Drop for PendingDropGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut g = self.state.lock().unwrap();
        if let Some(sess) = g.sessions.get_mut(&self.bridge_id) {
            sess.pending.remove(&self.tool_use_id);
        }
        g.pending_by_tool_use_id.remove(&self.tool_use_id);
    }
}

fn mcp_json_resp(status: StatusCode, payload: &Value) -> Response<Full<Bytes>> {
    let body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(body)))
        .unwrap()
}

fn empty_resp(status: StatusCode) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .body(Full::new(Bytes::new()))
        .unwrap()
}

async fn handle_mcp_http(
    req: Request<Incoming>,
    state: Arc<Mutex<BrokerState>>,
) -> Response<Full<Bytes>> {
    let is_http11 = req.version() == Version::HTTP_11;
    if !validate_loopback_host_header(req.headers().get(header::HOST), is_http11) {
        return mcp_json_resp(
            StatusCode::FORBIDDEN,
            &json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32000, "message": "Forbidden host" } }),
        );
    }

    let path = req.uri().path().to_string();
    let Some(rest) = path.strip_prefix("/mcp/") else {
        return empty_resp(StatusCode::NOT_FOUND);
    };
    if rest.is_empty() || rest.contains('/') {
        return empty_resp(StatusCode::NOT_FOUND);
    }
    let bridge_id = rest.to_string();

    if req.method() != Method::POST {
        return Response::builder()
            .status(StatusCode::METHOD_NOT_ALLOWED)
            .header(header::ALLOW, "POST")
            .body(Full::new(Bytes::new()))
            .unwrap();
    }

    if !state.lock().unwrap().sessions.contains_key(&bridge_id) {
        return mcp_json_resp(
            StatusCode::NOT_FOUND,
            &json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32000, "message": "Unknown bridge session" } }),
        );
    }

    let limited = Limited::new(req.into_body(), MAX_MCP_BODY_BYTES);
    let body_bytes = match tokio::time::timeout(Duration::from_secs(60), limited.collect()).await {
        Ok(Ok(collected)) => collected.to_bytes(),
        Ok(Err(err)) => {
            if err.downcast_ref::<LengthLimitError>().is_some() {
                return mcp_json_resp(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    &json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32000, "message": "MCP request body too large" } }),
                );
            }
            return mcp_json_resp(
                StatusCode::BAD_REQUEST,
                &json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32600, "message": "Invalid MCP request body" } }),
            );
        }
        Err(_) => {
            return mcp_json_resp(
                StatusCode::REQUEST_TIMEOUT,
                &json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32000, "message": "MCP request body timeout" } }),
            );
        }
    };

    // Re-verify session is still registered after awaiting body stream.
    if !state.lock().unwrap().sessions.contains_key(&bridge_id) {
        return mcp_json_resp(
            StatusCode::NOT_FOUND,
            &json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32000, "message": "Session closed" } }),
        );
    }

    let msg: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(_) => {
            return mcp_json_resp(
                StatusCode::BAD_REQUEST,
                &json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32700, "message": "Parse error" } }),
            );
        }
    };

    let Some(obj) = msg.as_object() else {
        return mcp_json_resp(
            StatusCode::BAD_REQUEST,
            &json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32600, "message": "Invalid Request" } }),
        );
    };

    // Notifications (no id) get 202 Accepted immediately.
    let Some(id) = obj.get("id").cloned() else {
        return empty_resp(StatusCode::ACCEPTED);
    };

    let method = obj.get("method").and_then(Value::as_str).unwrap_or("");
    let params = obj.get("params");

    let reply_ok = |result: Value| -> Response<Full<Bytes>> {
        mcp_json_resp(
            StatusCode::OK,
            &json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        )
    };
    let reply_err = |code: i64, message: &str| -> Response<Full<Bytes>> {
        mcp_json_resp(
            StatusCode::OK,
            &json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } }),
        )
    };

    match method {
        "initialize" => {
            let proto = params
                .and_then(|p| p.get("protocolVersion"))
                .and_then(Value::as_str)
                .unwrap_or(MCP_PROTOCOL_VERSION);
            let server_name = state
                .lock()
                .unwrap()
                .sessions
                .get(&bridge_id)
                .map(|s| s.mcp_name.clone())
                .unwrap_or_else(|| "cc".to_string());
            reply_ok(json!({
                "protocolVersion": proto,
                "capabilities": { "tools": {} },
                "serverInfo": { "name": server_name, "version": "1.0.0" },
            }))
        }
        "server/discover" | "ping" => reply_ok(json!({})),
        "tools/list" => {
            let tools = state
                .lock()
                .unwrap()
                .sessions
                .get(&bridge_id)
                .map(|s| s.tools.clone())
                .unwrap_or_default();
            reply_ok(json!({ "tools": tools }))
        }
        "tools/call" => {
            let name = params
                .and_then(|p| p.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();

            let raw_args = params.and_then(|p| p.get("arguments"));
            if let Some(a) = raw_args {
                if !a.is_object() {
                    return reply_ok(json!({
                        "isError": true,
                        "content": [{ "type": "text", "text": "Invalid tool arguments: expected JSON object" }],
                    }));
                }
            }
            let input = raw_args.cloned().unwrap_or_else(|| json!({}));

            let tool_use_id = make_tool_use_id();
            let (tx, rx) = oneshot::channel::<Option<McpToolResult>>();

            let on_tool_call: ToolCallHandler = {
                let mut g = state.lock().unwrap();
                let Some(sess) = g.sessions.get_mut(&bridge_id) else {
                    return mcp_json_resp(
                        StatusCode::NOT_FOUND,
                        &json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32000, "message": "Session closed" } }),
                    );
                };
                if name.is_empty() || !sess.tool_names.contains(&name) {
                    return reply_ok(json!({
                        "isError": true,
                        "content": [{ "type": "text", "text": format!("Unknown tool: {name}") }],
                    }));
                }
                sess.pending.insert(tool_use_id.clone(), PendingTool { tx });
                let cb = Arc::clone(&sess.on_tool_call);
                g.pending_by_tool_use_id
                    .insert(tool_use_id.clone(), bridge_id.clone());
                cb
            };

            let mut drop_guard = PendingDropGuard {
                state: Arc::clone(&state),
                bridge_id: bridge_id.clone(),
                tool_use_id: tool_use_id.clone(),
                active: true,
            };

            // Notify router synchronously after releasing broker lock so `tool_use` yields immediately.
            on_tool_call(BrokerToolCall {
                id: tool_use_id,
                name,
                input,
            });

            match rx.await {
                Ok(Some(result)) => {
                    drop_guard.active = false;
                    reply_ok(result.to_json())
                }
                _ => {
                    drop_guard.active = false;
                    mcp_json_resp(
                        StatusCode::OK,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "isError": true,
                                "content": [{ "type": "text", "text": "Tool call cancelled" }],
                            }
                        }),
                    )
                }
            }
        }
        _ => reply_err(-32601, &format!("Method not found: {method}")),
    }
}
