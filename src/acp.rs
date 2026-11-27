//! Manages the official `agy acp` child process over stdio JSON-RPC 2.0.
//! Acts as permission gatekeeper: approves only registered `mcp_cc_*` tools for each session,
//! denies built-in agy tools, serializes per-session `close` -> `resume` transitions,
//! and guarantees strict FIFO delivery of `session/update` notifications before `session/prompt` resolves.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc, oneshot};

use crate::config::pid_footprint_mb;

const INIT_TIMEOUT_MS: u64 = 30_000;
const SESSION_NEW_TIMEOUT_MS: u64 = 30_000;
const WEDGED_TIMEOUT_THRESHOLD: u32 = 2;
const MAX_TRACKED_TIMED_OUT_SESSIONS: usize = 512;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AvailableModel {
    pub model_id: String,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AcpError {
    pub message: String,
    pub rpc_code: Option<i64>,
    pub is_timeout: bool,
}

impl AcpError {
    fn msg(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            rpc_code: None,
            is_timeout: false,
        }
    }
}

impl std::fmt::Display for AcpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for AcpError {}

struct AllowedToolsEntry {
    mcp_name: String,
    prefix: String,
    seeding: bool,
    tools: HashSet<String>,
}

struct ClosingSessionGuard {
    inner: Arc<Mutex<AcpInner>>,
    session_id: String,
    notify: Arc<Notify>,
}

impl Drop for ClosingSessionGuard {
    fn drop(&mut self) {
        let mut g = self.inner.lock().unwrap();
        if let Some(cur) = g.closing_sessions.get(&self.session_id) {
            if Arc::ptr_eq(cur, &self.notify) {
                g.closing_sessions.remove(&self.session_id);
            }
        }
        drop(g);
        self.notify.notify_waiters();
    }
}

pub type SessionUpdateCallback = Arc<dyn Fn(&str, &Value) + Send + Sync + 'static>;
pub type DisconnectCallback = Arc<dyn Fn(String) + Send + Sync + 'static>;

struct AcpInner {
    generation: u64,
    ready: bool,
    /// Monotonic shutdown flag: once set to `true` by `shutdown()`, NEVER reset to `false`.
    shutting_down: bool,
    stdin_tx: Option<mpsc::UnboundedSender<String>>,
    child: Option<Child>,
    pending: HashMap<u64, oneshot::Sender<Result<Value, AcpError>>>,
    available_models: Vec<AvailableModel>,
    allowed_tools_by_session: HashMap<String, AllowedToolsEntry>,
    /// In-flight `session/close` barriers so `session/resume` for the same ACP ID never races teardown.
    closing_sessions: HashMap<String, Arc<Notify>>,
    /// Timed-out `session/new` RPC IDs whose late responses must be closed immediately to avoid leaks.
    timed_out_new_sessions: HashSet<u64>,
    /// Consecutive `session/new` timeouts on the current `agy acp` generation (triggers self-heal respawn).
    consecutive_new_session_timeouts: u32,
    /// Number of `session/new` calls completed by the current `agy acp` child generation.
    sessions_created_in_gen: u64,
    on_session_update: Option<SessionUpdateCallback>,
    on_disconnect: Option<DisconnectCallback>,
}

pub struct AcpClient {
    agy_bin: String,
    sandbox_cwd: PathBuf,
    next_id: AtomicU64,
    inner: Arc<Mutex<AcpInner>>,
    start_lock: AsyncMutex<()>,
    models_lock: AsyncMutex<()>,
}

impl AcpClient {
    pub fn new(agy_bin: String, sandbox_cwd: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            agy_bin,
            sandbox_cwd,
            next_id: AtomicU64::new(1),
            inner: Arc::new(Mutex::new(AcpInner {
                generation: 0,
                ready: false,
                shutting_down: false,
                stdin_tx: None,
                child: None,
                pending: HashMap::new(),
                available_models: Vec::new(),
                allowed_tools_by_session: HashMap::new(),
                closing_sessions: HashMap::new(),
                timed_out_new_sessions: HashSet::new(),
                consecutive_new_session_timeouts: 0,
                sessions_created_in_gen: 0,
                on_session_update: None,
                on_disconnect: None,
            })),
            start_lock: AsyncMutex::new(()),
            models_lock: AsyncMutex::new(()),
        })
    }

    pub fn set_callbacks(
        &self,
        on_update: SessionUpdateCallback,
        on_disconnect: DisconnectCallback,
    ) {
        let mut g = self.inner.lock().unwrap();
        g.on_session_update = Some(on_update);
        g.on_disconnect = Some(on_disconnect);
    }

    pub fn is_ready(&self) -> bool {
        let g = self.inner.lock().unwrap();
        !g.shutting_down
            && g.ready
            && g.stdin_tx.as_ref().is_some_and(|tx| !tx.is_closed())
    }

    pub fn available_models(&self) -> Vec<AvailableModel> {
        self.inner.lock().unwrap().available_models.clone()
    }

    pub fn child_footprint_mb(&self) -> u64 {
        let pid = self
            .inner
            .lock()
            .unwrap()
            .child
            .as_ref()
            .and_then(|c| c.id());
        match pid {
            Some(p) => pid_footprint_mb(p as libc::pid_t),
            None => 0,
        }
    }

    pub fn sessions_created(&self) -> u64 {
        self.inner.lock().unwrap().sessions_created_in_gen
    }

    pub async fn ensure_ready(self: &Arc<Self>) -> Result<(), AcpError> {
        {
            let g = self.inner.lock().unwrap();
            if g.shutting_down {
                return Err(AcpError::msg("AcpClient is shutting down"));
            }
            if g.ready && g.stdin_tx.as_ref().is_some_and(|tx| !tx.is_closed()) {
                return Ok(());
            }
        }

        let _guard = self.start_lock.lock().await;
        {
            let g = self.inner.lock().unwrap();
            if g.shutting_down {
                return Err(AcpError::msg("AcpClient is shutting down"));
            }
            if g.ready && g.stdin_tx.as_ref().is_some_and(|tx| !tx.is_closed()) {
                return Ok(());
            }
        }

        self.start_child().await
    }

    async fn start_child(self: &Arc<Self>) -> Result<(), AcpError> {
        if self.inner.lock().unwrap().shutting_down {
            return Err(AcpError::msg("AcpClient is shutting down"));
        }

        // Do NOT pass --dangerously-skip-permissions so `agy acp` asks us via
        // session/request_permission before any mutating/exec tool, letting us
        // allow only registered `mcp_cc_*` tools and deny built-in agy tools.
        // Disable default Antigravity customizations so the host harness (Claude Code) stays in control.
        let mut cmd = Command::new(&self.agy_bin);
        cmd.arg("acp")
            .arg("--include-default-customizations=false")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| AcpError::msg(format!("failed to spawn {} acp: {e}", self.agy_bin)))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| AcpError::msg("agy acp missing stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AcpError::msg("agy acp missing stdout"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| AcpError::msg("agy acp missing stderr"))?;

        let (stdin_tx, mut stdin_rx) = mpsc::unbounded_channel::<String>();

        let generation = {
            let mut g = self.inner.lock().unwrap();
            if g.shutting_down {
                let _ = child.start_kill();
                return Err(AcpError::msg("AcpClient is shutting down"));
            }
            g.ready = false;
            g.generation += 1;
            g.consecutive_new_session_timeouts = 0;
            g.sessions_created_in_gen = 0;
            g.timed_out_new_sessions.clear();
            g.stdin_tx = Some(stdin_tx.clone());
            if let Some(mut old_child) = g.child.replace(child) {
                let _ = old_child.start_kill();
            }
            g.generation
        };

        // Stdin writer task — on write error, tear down wedged child so ensure_ready() can respawn cleanly.
        let inner_for_stdin = Arc::clone(&self.inner);
        tokio::spawn(async move {
            let mut stdin = stdin;
            let mut write_failed = false;
            while let Some(line) = stdin_rx.recv().await {
                if let Err(err) = stdin.write_all(line.as_bytes()).await {
                    eprintln!("[agy-acp] stdin write error: {err}");
                    write_failed = true;
                    break;
                }
                if let Err(err) = stdin.write_all(b"\n").await {
                    eprintln!("[agy-acp] stdin newline error: {err}");
                    write_failed = true;
                    break;
                }
                if let Err(err) = stdin.flush().await {
                    eprintln!("[agy-acp] stdin flush error: {err}");
                    write_failed = true;
                    break;
                }
            }
            if write_failed {
                let mut g = inner_for_stdin.lock().unwrap();
                if g.generation == generation && !g.shutting_down {
                    g.ready = false;
                    g.stdin_tx = None;
                    if let Some(ref mut c) = g.child {
                        let _ = c.start_kill();
                    }
                }
            }
        });

        // Stderr logger task (lossy UTF-8 so arbitrary bytes never terminate reader)
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let line = String::from_utf8_lossy(&buf);
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            eprintln!("[agy-acp stderr] {trimmed}");
                        }
                    }
                }
            }
        });

        // Stdout JSON-RPC reader task (strict FIFO, lossy UTF-8 so non-UTF-8 bytes never kill agy acp)
        let inner_for_reader = Arc::clone(&self.inner);
        tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let is_current = inner_for_reader.lock().unwrap().generation == generation;
                        if !is_current {
                            return;
                        }
                        let line = String::from_utf8_lossy(&buf);
                        let trimmed = line.trim_end_matches(['\r', '\n']);
                        handle_stdout_line(&inner_for_reader, trimmed);
                    }
                }
            }

            // EOF on stdout -> process exited or closed stdout.
            let (pending_to_fail, on_disconnect, should_emit) = {
                let mut g = inner_for_reader.lock().unwrap();
                if g.generation != generation {
                    return;
                }
                let was_shutting_down = g.shutting_down;
                g.ready = false;
                g.stdin_tx = None;
                if let Some(mut c) = g.child.take() {
                    let _ = c.start_kill();
                }
                g.allowed_tools_by_session.clear();
                g.timed_out_new_sessions.clear();
                g.consecutive_new_session_timeouts = 0;
                g.sessions_created_in_gen = 0;
                let pending: Vec<_> = g.pending.drain().map(|(_, tx)| tx).collect();
                let cb = g.on_disconnect.clone();
                (pending, cb, !was_shutting_down)
            };

            let reason = "agy acp process exited".to_string();
            if should_emit {
                eprintln!("[agy-acp] {reason}");
            }
            for tx in pending_to_fail {
                let _ = tx.send(Err(AcpError::msg(reason.clone())));
            }
            if should_emit {
                if let Some(cb) = on_disconnect {
                    cb(reason);
                }
            }
        });

        // Perform ACP initialize handshake
        let init_res = self
            .rpc(
                "initialize",
                json!({
                    "protocolVersion": 1,
                    "clientCapabilities": {},
                    "clientInfo": { "name": "agy-bridge", "version": "1.0.0" },
                }),
                INIT_TIMEOUT_MS,
            )
            .await;

        match init_res {
            Ok(_) => {
                let mut g = self.inner.lock().unwrap();
                if g.shutting_down {
                    return Err(AcpError::msg("AcpClient is shutting down"));
                }
                if g.generation == generation {
                    g.ready = true;
                    Ok(())
                } else {
                    Err(AcpError::msg("agy acp restarted during initialize"))
                }
            }
            Err(err) => {
                // Clean up failed child; bump generation to suppress spurious on_disconnect without touching shutting_down.
                let pending_to_fail: Vec<_> = {
                    let mut g = self.inner.lock().unwrap();
                    if g.generation == generation {
                        g.generation += 1;
                        g.ready = false;
                        g.stdin_tx = None;
                        if let Some(mut c) = g.child.take() {
                            let _ = c.start_kill();
                        }
                        g.allowed_tools_by_session.clear();
                        g.pending.drain().map(|(_, tx)| tx).collect()
                    } else {
                        Vec::new()
                    }
                };
                for tx in pending_to_fail {
                    let _ = tx.send(Err(err.clone()));
                }
                Err(err)
            }
        }
    }

    pub async fn rpc(&self, method: &str, params: Value, timeout_ms: u64) -> Result<Value, AcpError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel::<Result<Value, AcpError>>();
        let payload = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))
        .map_err(|e| AcpError::msg(format!("serialize RPC error: {e}")))?;

        {
            let mut g = self.inner.lock().unwrap();
            let Some(stdin_tx) = g.stdin_tx.clone() else {
                return Err(AcpError::msg("agy acp stdin is not writable"));
            };
            g.pending.insert(id, tx);
            if stdin_tx.send(payload).is_err() {
                g.pending.remove(&id);
                g.ready = false;
                g.stdin_tx = None;
                if let Some(ref mut c) = g.child {
                    let _ = c.start_kill();
                }
                return Err(AcpError::msg("agy acp stdin closed"));
            }
        }

        if timeout_ms > 0 {
            match tokio::time::timeout(Duration::from_millis(timeout_ms), rx).await {
                Ok(Ok(res)) => res,
                Ok(Err(_)) => Err(AcpError::msg(format!("ACP RPC {method} cancelled"))),
                Err(_) => {
                    let mut g = self.inner.lock().unwrap();
                    g.pending.remove(&id);
                    if method == "session/new"
                        && g.timed_out_new_sessions.len() < MAX_TRACKED_TIMED_OUT_SESSIONS
                    {
                        g.timed_out_new_sessions.insert(id);
                    }
                    Err(AcpError {
                        message: format!("ACP RPC {method} timed out after {timeout_ms}ms"),
                        rpc_code: None,
                        is_timeout: true,
                    })
                }
            }
        } else {
            match rx.await {
                Ok(res) => res,
                Err(_) => Err(AcpError::msg(format!("ACP RPC {method} cancelled"))),
            }
        }
    }

    pub fn set_session_allowed_tools(
        &self,
        session_id: &str,
        tool_names: &[String],
        mcp_name: Option<&str>,
        seeding: bool,
    ) {
        let mut g = self.inner.lock().unwrap();
        let existing_mcp = g
            .allowed_tools_by_session
            .get(session_id)
            .map(|e| e.mcp_name.clone());
        let resolved_mcp = mcp_name
            .map(String::from)
            .or(existing_mcp)
            .unwrap_or_else(|| "cc".to_string());
        let prefix = format!("mcp_{resolved_mcp}_");
        let tools: HashSet<String> = tool_names.iter().cloned().collect();
        g.allowed_tools_by_session.insert(
            session_id.to_string(),
            AllowedToolsEntry {
                mcp_name: resolved_mcp,
                prefix,
                seeding,
                tools,
            },
        );
    }

    pub fn resolve_target_model(
        &self,
        requested_model: Option<&str>,
        fallback_model: Option<&str>,
        current_model_id: Option<&str>,
    ) -> Option<String> {
        let available = self.inner.lock().unwrap().available_models.clone();
        if available.is_empty() {
            return requested_model
                .or(fallback_model)
                .map(String::from);
        }
        if let Some(req) = requested_model {
            if available.iter().any(|m| m.model_id == req) {
                return Some(req.to_string());
            }
        }
        if let Some(fb) = fallback_model {
            if available.iter().any(|m| m.model_id == fb) {
                return Some(fb.to_string());
            }
        }
        if let Some(cur) = current_model_id {
            if available.iter().any(|m| m.model_id == cur) {
                return Some(cur.to_string());
            }
        }
        available.first().map(|m| m.model_id.clone())
    }

    pub async fn set_model(
        self: &Arc<Self>,
        session_id: &str,
        requested_model: &str,
        fallback_model: &str,
    ) -> Result<Option<String>, AcpError> {
        self.ensure_ready().await?;
        let target = self.resolve_target_model(Some(requested_model), Some(fallback_model), None);
        let Some(target_model) = target else {
            return Ok(None);
        };
        self.rpc(
            "session/set_model",
            json!({ "sessionId": session_id, "modelId": target_model }),
            15_000,
        )
        .await?;
        Ok(Some(target_model))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn new_session(
        self: &Arc<Self>,
        cwd: &PathBuf,
        mcp_url: Option<&str>,
        mcp_name: &str,
        system_append: Option<&str>,
        model: Option<&str>,
        fallback_model: Option<&str>,
        allowed_tool_names: &[String],
        seeding: bool,
    ) -> Result<(String, Option<String>), AcpError> {
        self.ensure_ready().await?;
        let mcp_servers = match mcp_url {
            Some(url) => json!([{ "type": "http", "name": mcp_name, "url": url }]),
            None => json!([]),
        };
        let mut agy_meta = serde_json::Map::new();
        agy_meta.insert("disableBuiltInTools".into(), Value::Bool(true));
        if let Some(append) = system_append {
            if !append.is_empty() {
                agy_meta.insert("systemPrompt".into(), json!({ "append": append }));
            }
        }
        let params = json!({
            "cwd": cwd.to_string_lossy(),
            "disableBuiltInTools": true,
            "disable_built_in_tools": true,
            "mcpServers": mcp_servers,
            "_meta": {
                "disableBuiltInTools": true,
                "disable_built_in_tools": true,
                "antigravity": Value::Object(agy_meta),
            },
        });

        let mut res_opt = None;
        for attempt in 0..2 {
            self.ensure_ready().await?;
            let gen_before = self.inner.lock().unwrap().generation;
            match self
                .rpc("session/new", params.clone(), SESSION_NEW_TIMEOUT_MS)
                .await
            {
                Ok(r) => {
                    let mut g = self.inner.lock().unwrap();
                    if g.generation == gen_before {
                        g.consecutive_new_session_timeouts = 0;
                        g.sessions_created_in_gen += 1;
                    }
                    res_opt = Some(r);
                    break;
                }
                Err(err) => {
                    if attempt == 0 && err.is_timeout {
                        let action = {
                            let mut g = self.inner.lock().unwrap();
                            if g.shutting_down {
                                0u8 // fail
                            } else if g.generation != gen_before {
                                1u8 // another caller already respawned -> retry
                            } else {
                                g.consecutive_new_session_timeouts += 1;
                                if g.consecutive_new_session_timeouts >= WEDGED_TIMEOUT_THRESHOLD {
                                    2u8 // respawn and retry
                                } else {
                                    0u8
                                }
                            }
                        };
                        if action == 1 {
                            continue;
                        }
                        if action == 2 {
                            self.force_respawn_child(
                                gen_before,
                                "agy acp wedged on session/new (consecutive timeouts); respawning",
                            )
                            .await;
                            continue;
                        }
                    }
                    return Err(err);
                }
            }
        }
        let res = res_opt.ok_or_else(|| AcpError::msg("ACP session/new failed after retry"))?;
        let session_id = res
            .get("sessionId")
            .or_else(|| res.get("session_id"))
            .and_then(Value::as_str)
            .ok_or_else(|| AcpError::msg(format!("ACP session/new returned no sessionId: {res}")))?
            .to_string();

        self.set_session_allowed_tools(&session_id, allowed_tool_names, Some(mcp_name), seeding);
        self.update_models_from_response(&res);

        let current_model = res
            .get("models")
            .and_then(|m| m.get("currentModelId"))
            .and_then(Value::as_str);
        let target = self.resolve_target_model(model, fallback_model, current_model);
        if let Some(ref t) = target {
            if Some(t.as_str()) != current_model {
                if let Err(err) = self
                    .rpc(
                        "session/set_model",
                        json!({ "sessionId": session_id, "modelId": t }),
                        15_000,
                    )
                    .await
                {
                    self.close_session(&session_id).await;
                    return Err(err);
                }
            }
        }
        Ok((session_id, target.or_else(|| current_model.map(String::from))))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn resume_session(
        self: &Arc<Self>,
        session_id: &str,
        cwd: &PathBuf,
        mcp_url: Option<&str>,
        mcp_name: &str,
        model: Option<&str>,
        fallback_model: Option<&str>,
        allowed_tool_names: &[String],
    ) -> Result<(String, Option<String>), AcpError> {
        self.ensure_ready().await?;

        // Wait for any in-flight `close_session` on this exact ACP session ID so teardown can never
        // delete the newly resumed session's `allowed_tools_by_session` or kill the resumed handle.
        loop {
            let pending_close = {
                let g = self.inner.lock().unwrap();
                g.closing_sessions.get(session_id).cloned()
            };
            let Some(notify) = pending_close else {
                break;
            };
            notify.notified().await;
        }

        let mcp_servers = match mcp_url {
            Some(url) => json!([{ "type": "http", "name": mcp_name, "url": url }]),
            None => json!([]),
        };
        let params = json!({
            "sessionId": session_id,
            "cwd": cwd.to_string_lossy(),
            "mcpServers": mcp_servers,
        });

        let res = self.rpc("session/resume", params, 60_000).await?;
        let resumed_id = res
            .get("sessionId")
            .or_else(|| res.get("session_id"))
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or_else(|| session_id.to_string());

        self.set_session_allowed_tools(&resumed_id, allowed_tool_names, Some(mcp_name), false);
        self.update_models_from_response(&res);

        let current_model = res
            .get("models")
            .and_then(|m| m.get("currentModelId"))
            .and_then(Value::as_str);
        let target = self.resolve_target_model(model, fallback_model, current_model);
        if let Some(ref t) = target {
            if Some(t.as_str()) != current_model {
                if let Err(err) = self
                    .rpc(
                        "session/set_model",
                        json!({ "sessionId": resumed_id, "modelId": t }),
                        15_000,
                    )
                    .await
                {
                    self.close_session(&resumed_id).await;
                    return Err(err);
                }
            }
        }
        Ok((resumed_id, target.or_else(|| current_model.map(String::from))))
    }

    pub async fn prompt(
        self: &Arc<Self>,
        session_id: &str,
        prompt_blocks: Vec<Value>,
    ) -> Result<Value, AcpError> {
        self.ensure_ready().await?;
        self.rpc(
            "session/prompt",
            json!({ "sessionId": session_id, "prompt": prompt_blocks }),
            0,
        )
        .await
    }

    pub async fn cancel(&self, session_id: &str) {
        if !self.is_ready() {
            return;
        }
        let _ = self
            .rpc("session/cancel", json!({ "sessionId": session_id }), 5_000)
            .await;
    }

    pub async fn close_session(&self, session_id: &str) {
        let notify = Arc::new(Notify::new());
        {
            let mut g = self.inner.lock().unwrap();
            g.closing_sessions
                .insert(session_id.to_string(), Arc::clone(&notify));
            g.allowed_tools_by_session.remove(session_id);
        }
        let _guard = ClosingSessionGuard {
            inner: Arc::clone(&self.inner),
            session_id: session_id.to_string(),
            notify,
        };
        if !self.is_ready() {
            return;
        }
        let _ = self
            .rpc("session/close", json!({ "sessionId": session_id }), 5_000)
            .await;
    }

    pub async fn list_models(self: &Arc<Self>) -> Result<Vec<AvailableModel>, AcpError> {
        {
            let g = self.inner.lock().unwrap();
            if !g.available_models.is_empty() {
                return Ok(g.available_models.clone());
            }
        }
        let _guard = self.models_lock.lock().await;
        {
            let g = self.inner.lock().unwrap();
            if !g.available_models.is_empty() {
                return Ok(g.available_models.clone());
            }
        }
        // Run probe in a spawned task so HTTP client disconnect cannot leak an unclosed ACP probe session.
        let client = Arc::clone(self);
        let join_res = tokio::spawn(async move {
            let (sid, _) = client
                .new_session(&client.sandbox_cwd, None, "cc", None, None, None, &[], false)
                .await?;
            client.close_session(&sid).await;
            Ok::<Vec<AvailableModel>, AcpError>(client.inner.lock().unwrap().available_models.clone())
        })
        .await;
        match join_res {
            Ok(res) => res,
            Err(err) => Err(AcpError::msg(format!("list_models task failed: {err}"))),
        }
    }

    pub fn prewarm(self: &Arc<Self>) {
        if self.inner.lock().unwrap().shutting_down {
            return;
        }
        let client = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(err) = client.list_models().await {
                if !client.inner.lock().unwrap().shutting_down {
                    eprintln!("[agy-acp] prewarm failed: {err}");
                }
            }
        });
    }

    pub fn prewarm_child(self: &Arc<Self>) {
        if self.inner.lock().unwrap().shutting_down {
            return;
        }
        let client = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(err) = client.ensure_ready().await {
                if !client.inner.lock().unwrap().shutting_down {
                    eprintln!("[agy-acp] prewarm child failed: {err}");
                }
            }
        });
    }

    /// Terminate a wedged `agy acp` child once for `expected_generation` so callers respawn cleanly.
    pub async fn force_respawn_child(&self, expected_generation: u64, reason: &str) -> bool {
        let (child_opt, pending_to_fail, on_disconnect) = {
            let mut g = self.inner.lock().unwrap();
            if g.shutting_down || g.generation != expected_generation {
                return false;
            }
            g.generation += 1;
            g.ready = false;
            g.stdin_tx = None;
            g.consecutive_new_session_timeouts = 0;
            g.sessions_created_in_gen = 0;
            g.allowed_tools_by_session.clear();
            g.timed_out_new_sessions.clear();
            let child = g.child.take();
            let pending: Vec<_> = g.pending.drain().map(|(_, tx)| tx).collect();
            let cb = g.on_disconnect.clone();
            (child, pending, cb)
        };
        eprintln!("[agy-acp] {reason}");
        let err = AcpError::msg(reason);
        for tx in pending_to_fail {
            let _ = tx.send(Err(err.clone()));
        }
        if let Some(cb) = on_disconnect {
            cb(reason.to_string());
        }
        terminate_child(child_opt, Duration::from_secs(1)).await;
        true
    }

    /// Gracefully recycle `agy acp` ONLY if zero RPCs and zero `session/close` calls are in flight.
    pub async fn recycle_if_idle(&self, reason: &str) -> bool {
        let _start_guard = self.start_lock.lock().await;
        let child_opt = {
            let mut g = self.inner.lock().unwrap();
            if g.shutting_down
                || !g.ready
                || !g.pending.is_empty()
                || !g.closing_sessions.is_empty()
            {
                return false;
            }
            g.generation += 1;
            g.ready = false;
            g.stdin_tx = None;
            g.consecutive_new_session_timeouts = 0;
            g.sessions_created_in_gen = 0;
            g.allowed_tools_by_session.clear();
            g.timed_out_new_sessions.clear();
            g.child.take()
        };
        eprintln!("[agy-acp] {reason}");
        terminate_child(child_opt, Duration::from_secs(2)).await;
        true
    }

    pub async fn shutdown(&self) {
        let (child_opt, pending_to_fail) = {
            let mut g = self.inner.lock().unwrap();
            g.shutting_down = true;
            g.ready = false;
            g.stdin_tx = None;
            g.allowed_tools_by_session.clear();
            g.timed_out_new_sessions.clear();
            let child = g.child.take();
            let pending: Vec<_> = g.pending.drain().map(|(_, tx)| tx).collect();
            (child, pending)
        };
        let err = AcpError::msg("AcpClient shutting down");
        for tx in pending_to_fail {
            let _ = tx.send(Err(err.clone()));
        }
        terminate_child(child_opt, Duration::from_secs(2)).await;
    }

    fn update_models_from_response(&self, res: &Value) {
        let Some(arr) = res
            .get("models")
            .and_then(|m| m.get("availableModels"))
            .and_then(Value::as_array)
        else {
            return;
        };
        if arr.is_empty() {
            return;
        }
        let mut parsed = Vec::with_capacity(arr.len());
        for item in arr {
            if let Some(id) = item.get("modelId").and_then(Value::as_str) {
                let name = item.get("name").and_then(Value::as_str).map(String::from);
                parsed.push(AvailableModel {
                    model_id: id.to_string(),
                    name,
                });
            }
        }
        if !parsed.is_empty() {
            self.inner.lock().unwrap().available_models = parsed;
        }
    }
}

async fn terminate_child(child_opt: Option<Child>, grace: Duration) {
    if let Some(mut child) = child_opt {
        if let Some(pid) = child.id() {
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGTERM);
            }
        }
        if tokio::time::timeout(grace, child.wait()).await.is_err() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
}

fn handle_stdout_line(inner: &Arc<Mutex<AcpInner>>, line: &str) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    let msg: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => {
            let preview: String = trimmed.chars().take(200).collect();
            eprintln!("[agy-acp] non-JSON stdout: {preview}");
            return;
        }
    };
    let Some(obj) = msg.as_object() else {
        return;
    };

    // Response to one of our outgoing RPCs
    if let Some(id_val) = obj.get("id") {
        if !obj.contains_key("method") {
            if let Some(id) = id_val.as_u64() {
                let (entry, late_orphan_tx) = {
                    let mut g = inner.lock().unwrap();
                    let entry = g.pending.remove(&id);
                    if entry.is_none() && g.timed_out_new_sessions.remove(&id) {
                        (None, g.stdin_tx.clone())
                    } else {
                        (entry, None)
                    }
                };
                if let Some(tx) = entry {
                    if let Some(err_obj) = obj.get("error") {
                        let message = err_obj
                            .get("message")
                            .and_then(Value::as_str)
                            .map(String::from)
                            .unwrap_or_else(|| err_obj.to_string());
                        let rpc_code = err_obj.get("code").and_then(Value::as_i64);
                        let _ = tx.send(Err(AcpError {
                            message,
                            rpc_code,
                            is_timeout: false,
                        }));
                    } else {
                        let _ = tx.send(Ok(obj.get("result").cloned().unwrap_or(Value::Null)));
                    }
                } else if let Some(stdin_tx) = late_orphan_tx {
                    if let Some(sid) = obj
                        .get("result")
                        .and_then(|r| r.get("sessionId").or_else(|| r.get("session_id")))
                        .and_then(Value::as_str)
                    {
                        eprintln!(
                            "[agy-acp] closing late orphaned session {sid} after session/new timeout"
                        );
                        if let Ok(close_line) = serde_json::to_string(&json!({
                            "jsonrpc": "2.0",
                            "id": 0,
                            "method": "session/close",
                            "params": { "sessionId": sid },
                        })) {
                            let _ = stdin_tx.send(close_line);
                        }
                    }
                }
            }
            return;
        }

        // Server -> Client request (e.g. session/request_permission)
        handle_server_request(inner, id_val, obj);
        return;
    }

    // Server -> Client notification (e.g. session/update)
    if obj.get("method").and_then(Value::as_str) == Some("session/update") {
        if let Some(params) = obj.get("params").and_then(Value::as_object) {
            let sid = params
                .get("sessionId")
                .or_else(|| params.get("session_id"))
                .and_then(Value::as_str);
            let update = params.get("update");
            if let (Some(sid), Some(update)) = (sid, update) {
                let cb = inner.lock().unwrap().on_session_update.clone();
                if let Some(cb) = cb {
                    cb(sid, update);
                }
            }
        }
    }
}

fn match_host_tool_name<'a>(entry: &AllowedToolsEntry, name: &'a str) -> Option<&'a str> {
    let rest = name.strip_prefix(&entry.prefix)?;
    if entry.tools.contains(rest) {
        return Some(rest);
    }
    // `agy` may insert an 8-hex collision suffix (`mcp_<mcpName>_<8hex>_<ToolName>`).
    if rest.len() > 9 && rest.as_bytes()[8] == b'_' {
        let hex_part = &rest[..8];
        if hex_part.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            let after_suffix = &rest[9..];
            if entry.tools.contains(after_suffix) {
                return Some(after_suffix);
            }
        }
    }
    None
}

fn handle_server_request(
    inner: &Arc<Mutex<AcpInner>>,
    id: &Value,
    obj: &serde_json::Map<String, Value>,
) {
    let method = obj.get("method").and_then(Value::as_str).unwrap_or("");
    if method == "session/request_permission" {
        let params = obj.get("params");
        let sid = params
            .and_then(|p| p.get("sessionId").or_else(|| p.get("session_id")))
            .and_then(Value::as_str)
            .unwrap_or("");
        let name = params
            .and_then(|p| p.get("toolCall"))
            .and_then(|tc| tc.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let options = params
            .and_then(|p| p.get("options"))
            .and_then(Value::as_array);

        let (is_allowed, is_seeding, stdin_tx) = {
            let g = inner.lock().unwrap();
            let (allowed, seeding) = match g.allowed_tools_by_session.get(sid) {
                Some(entry) => {
                    let allowed = !entry.seeding && match_host_tool_name(entry, name).is_some();
                    (allowed, entry.seeding)
                }
                None => (false, false),
            };
            (allowed, seeding, g.stdin_tx.clone())
        };

        let outcome = if is_allowed {
            pick_option(options, &["allow_once", "allow_always"], &["allow"])
        } else {
            if !is_seeding {
                eprintln!("[agy-acp] denied non-host tool call: {name}");
            }
            pick_option(options, &["reject_once"], &["deny", "reject"])
        };

        if let Some(tx) = stdin_tx {
            if let Ok(line) = serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "outcome": outcome },
            })) {
                let _ = tx.send(line);
            }
        }
        return;
    }

    let stdin_tx = inner.lock().unwrap().stdin_tx.clone();
    if let Some(tx) = stdin_tx {
        if let Ok(line) = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("Method not found: {method}") },
        })) {
            let _ = tx.send(line);
        }
    }
}

fn pick_option(
    options: Option<&Vec<Value>>,
    preferred_kinds: &[&str],
    id_substrings: &[&str],
) -> Value {
    if let Some(opts) = options {
        for wanted_kind in preferred_kinds {
            if let Some(opt) = opts
                .iter()
                .find(|o| o.get("kind").and_then(Value::as_str) == Some(*wanted_kind))
            {
                if let Some(oid) = opt.get("optionId").and_then(Value::as_str) {
                    return json!({ "outcome": "selected", "optionId": oid });
                }
            }
        }
        for sub in id_substrings {
            if let Some(opt) = opts.iter().find(|o| {
                o.get("optionId")
                    .and_then(Value::as_str)
                    .map(|s| s.to_ascii_lowercase().contains(sub))
                    .unwrap_or(false)
            }) {
                if let Some(oid) = opt.get("optionId").and_then(Value::as_str) {
                    return json!({ "outcome": "selected", "optionId": oid });
                }
            }
        }
    }
    json!({ "outcome": "cancelled" })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_tool_matcher_handles_direct_and_collision_suffix() {
        let entry = AllowedToolsEntry {
            mcp_name: "cc_34cd9d3d".into(),
            prefix: "mcp_cc_34cd9d3d_".into(),
            seeding: false,
            tools: ["Read".into(), "Bash".into()].into_iter().collect(),
        };
        assert_eq!(match_host_tool_name(&entry, "mcp_cc_34cd9d3d_Read"), Some("Read"));
        assert_eq!(
            match_host_tool_name(&entry, "mcp_cc_34cd9d3d_88f3fea4_Read"),
            Some("Read")
        );
        assert_eq!(match_host_tool_name(&entry, "run_command"), None);
        assert_eq!(match_host_tool_name(&entry, "mcp_cc_other_Read"), None);
        assert_eq!(match_host_tool_name(&entry, "mcp_cc_34cd9d3d_Write"), None);
    }

    #[test]
    fn late_session_new_response_closes_orphaned_session() {
        let (stdin_tx, mut stdin_rx) = mpsc::unbounded_channel::<String>();
        let inner = Arc::new(Mutex::new(AcpInner {
            generation: 1,
            ready: true,
            shutting_down: false,
            stdin_tx: Some(stdin_tx),
            child: None,
            pending: HashMap::new(),
            available_models: Vec::new(),
            allowed_tools_by_session: HashMap::new(),
            closing_sessions: HashMap::new(),
            timed_out_new_sessions: [42u64].into_iter().collect(),
            consecutive_new_session_timeouts: 1,
            sessions_created_in_gen: 0,
            on_session_update: None,
            on_disconnect: None,
        }));

        handle_stdout_line(
            &inner,
            r#"{"jsonrpc":"2.0","id":42,"result":{"sessionId":"orphan-sid-999"}}"#,
        );

        assert!(!inner.lock().unwrap().timed_out_new_sessions.contains(&42));
        let sent = stdin_rx.try_recv().expect("expected session/close on stdin");
        let parsed: Value = serde_json::from_str(&sent).unwrap();
        assert_eq!(parsed.get("method").and_then(Value::as_str), Some("session/close"));
        assert_eq!(
            parsed
                .get("params")
                .and_then(|p| p.get("sessionId"))
                .and_then(Value::as_str),
            Some("orphan-sid-999")
        );
    }
}
