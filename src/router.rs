//! Routes Anthropic /v1/messages requests onto live `agy acp` sessions using
//! Suspend-and-Yield for tool calls, resilient warm reuse + disk-backed `session/resume`,
//! ephemeral side-query isolation, multi-turn seeding for oversized legacy imports,
//! and isolated sessions for parallel Claude Code subagents.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use http::{Response, StatusCode};
use serde_json::{Value, json};
use tokio::sync::oneshot;

use crate::acp::AcpClient;
use crate::anthropic::{
    AnthropicResponseWriter, BridgeBody, ConversationFingerprint, InitialTransferPlan,
    MAX_INITIAL_PROMPT_BYTES, SEED_CHUNK_BYTES, TrailingToolResult, TurnUsage,
    anthropic_tool_to_mcp, build_acp_system_append, compute_conversation_fingerprint,
    error_response, estimate_acp_prompt_tokens, estimate_content_tokens, estimate_tokens,
    extract_metadata_session_id, extract_system_text, extract_trailing_tool_turn,
    filter_tools_for_choice, hash_str, hash_value, normalize_turn_usage,
    plan_initial_acp_transfer, split_continuation_prefix, trailing_messages_to_acp_blocks,
};
use crate::broker::{BrokerToolCall, ToolBroker};
use crate::config::{
    Config, current_footprint_mb, ensure_private_dir, now_ms, random_hex, write_private_file,
};
use crate::store::{CoreConfig, MatchType, PersistedSessionRecord, SessionStore};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionState {
    Creating,
    Seeding,
    Switching,
    Streaming,
    WaitingTool,
    Idle,
    Closed,
}

#[derive(Debug, Clone, Default)]
pub struct RouterMetrics {
    pub tool_resumes: u64,
    pub warm_hits: u64,
    pub warm_tail_hits: u64,
    pub resume_hits: u64,
    pub resume_tail_hits: u64,
    pub cold_starts: u64,
    pub seeded_starts: u64,
    pub ephemeral_queries: u64,
}

#[derive(Debug, Clone, Copy)]
struct SideQueryProfile {
    ephemeral: bool,
    suppress_tools: bool,
    strip_system: bool,
    max_prompt_bytes: Option<usize>,
}

struct SessionInner {
    bridge_id: String,
    mcp_name: String,
    acp_session_id: Option<String>,
    model: String,
    system_hash: String,
    has_tools: bool,
    tool_choice_hash: String,
    tools_hash: String,
    metadata_session_id: String,
    ephemeral: bool,
    state: SessionState,
    active_writer: Option<Arc<AnthropicResponseWriter>>,
    active_req_messages: Option<Vec<Value>>,
    prompt_in_flight: bool,
    buffered_updates: Vec<Value>,
    pending_tool_batch: Vec<BrokerToolCall>,
    yielded_tool_ids: HashSet<String>,
    batch_flush_scheduled: bool,
    resuming_tool: bool,
    last_completed_fingerprint: Option<ConversationFingerprint>,
    last_acp_used_tokens: u64,
    estimated_seed_tokens: u64,
    overflow_file_path: Option<PathBuf>,
    last_activity_at: u64,
    closed: bool,
}

struct BridgeSession {
    inner: Mutex<SessionInner>,
}

impl BridgeSession {
    fn new(
        bridge_id: String,
        mcp_name: String,
        model: String,
        core: &CoreConfig,
        tools_hash: String,
        ephemeral: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(SessionInner {
                bridge_id,
                mcp_name,
                acp_session_id: None,
                model,
                system_hash: core.system_hash.clone(),
                has_tools: core.has_tools,
                tool_choice_hash: core.tool_choice_hash.clone(),
                tools_hash,
                metadata_session_id: core.metadata_session_id.clone(),
                ephemeral,
                state: SessionState::Creating,
                active_writer: None,
                active_req_messages: None,
                prompt_in_flight: false,
                buffered_updates: Vec::new(),
                pending_tool_batch: Vec::new(),
                yielded_tool_ids: HashSet::new(),
                batch_flush_scheduled: false,
                resuming_tool: false,
                last_completed_fingerprint: None,
                last_acp_used_tokens: 0,
                estimated_seed_tokens: 0,
                overflow_file_path: None,
                last_activity_at: now_ms(),
                closed: false,
            }),
        })
    }
}

struct RouterState {
    sessions_by_bridge_id: HashMap<String, Arc<BridgeSession>>,
    sessions_by_acp_id: HashMap<String, Arc<BridgeSession>>,
    resuming_acp_ids: HashSet<String>,
    in_flight_creates: usize,
    shutting_down: bool,
    metrics: RouterMetrics,
}

pub struct SessionRouter {
    config: Config,
    acp: Arc<AcpClient>,
    broker: Arc<ToolBroker>,
    store: Arc<SessionStore>,
    state: Mutex<RouterState>,
    gc_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    store_flush_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl SessionRouter {
    pub fn new(
        config: Config,
        acp: Arc<AcpClient>,
        broker: Arc<ToolBroker>,
        store: Arc<SessionStore>,
    ) -> Arc<Self> {
        let _ = ensure_private_dir(&config.sandbox_cwd);
        let _ = ensure_private_dir(&config.overflow_dir);

        let router = Arc::new(Self {
            config,
            acp: Arc::clone(&acp),
            broker,
            store: Arc::clone(&store),
            state: Mutex::new(RouterState {
                sessions_by_bridge_id: HashMap::new(),
                sessions_by_acp_id: HashMap::new(),
                resuming_acp_ids: HashSet::new(),
                in_flight_creates: 0,
                shutting_down: false,
                metrics: RouterMetrics::default(),
            }),
            gc_task: Mutex::new(None),
            store_flush_task: Mutex::new(None),
        });

        router.prune_stale_overflow_files();

        let router_for_update = Arc::downgrade(&router);
        let router_for_disc = Arc::downgrade(&router);
        acp.set_callbacks(
            Arc::new(move |sid, update| {
                if let Some(r) = router_for_update.upgrade() {
                    r.on_acp_update(sid, update);
                }
            }),
            Arc::new(move |reason| {
                if let Some(r) = router_for_disc.upgrade() {
                    r.on_acp_disconnect(&reason);
                }
            }),
        );

        let flush_handle = store.spawn_flusher();
        *router.store_flush_task.lock().unwrap() = Some(flush_handle);

        let router_for_gc = Arc::downgrade(&router);
        let gc_handle = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(60));
            interval.tick().await;
            loop {
                interval.tick().await;
                let Some(r) = router_for_gc.upgrade() else {
                    break;
                };
                r.gc_idle_sessions();
                r.maybe_recycle_acp().await;
            }
        });
        *router.gc_task.lock().unwrap() = Some(gc_handle);

        router
    }

    pub fn resolve_model(&self, requested_model: Option<&str>) -> String {
        let raw = requested_model
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.config.default_model);
        let cleaned = strip_model_suffix(raw);
        if cleaned.is_empty() {
            return self.config.default_model.clone();
        }
        let available = self.acp.available_models();
        if available.is_empty() {
            if cleaned.starts_with("gemini-") || cleaned.starts_with("claude-") {
                return cleaned;
            }
            return self.config.default_model.clone();
        }
        if available.iter().any(|m| m.model_id == cleaned) {
            return cleaned;
        }
        self.config.default_model.clone()
    }

    fn resolve_seed_model(&self, target_model: &str) -> String {
        let available = self.acp.available_models();
        if available.is_empty() {
            return self.config.seed_model.clone();
        }
        if available.iter().any(|m| m.model_id == self.config.seed_model) {
            return self.config.seed_model.clone();
        }
        if let Some(m) = available.iter().find(|m| {
            let l = m.model_id.to_ascii_lowercase();
            l.contains("flash") && l.contains("low")
        }) {
            return m.model_id.clone();
        }
        if let Some(m) = available
            .iter()
            .find(|m| m.model_id.to_ascii_lowercase().contains("flash"))
        {
            return m.model_id.clone();
        }
        target_model.to_string()
    }

    /// Main entry point for `POST /v1/messages`.
    pub async fn handle_message(self: &Arc<Self>, body: Value) -> Response<BridgeBody> {
        if self.state.lock().unwrap().shutting_down {
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "Bridge is shutting down",
            );
        }

        let requested_model = body
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.config.default_model)
            .to_string();
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let tool_choice = body.get("tool_choice").cloned();
        let thinking_enabled = body
            .get("thinking")
            .and_then(|t| t.get("type"))
            .and_then(Value::as_str)
            != Some("disabled");

        // 1. FAST PATH: Resume a suspended tool turn BEFORE hashing system/history or estimating full tokens.
        let side_query = classify_side_query(&body, &messages, tool_choice.as_ref(), thinking_enabled);
        let trailing_tool_turn = if side_query.suppress_tools {
            None
        } else {
            extract_trailing_tool_turn(&messages)
        };

        if let Some(tool_turn) = trailing_tool_turn {
            let ids: Vec<String> = tool_turn
                .tool_results
                .iter()
                .map(|tr| tr.tool_use_id.clone())
                .collect();
            if let Some(matched_bid) = self.broker.find_session_by_tool_use_ids(&ids) {
                if self.broker.has_matching_pending_tool(&matched_bid, &ids) {
                    let maybe_sess = self
                        .state
                        .lock()
                        .unwrap()
                        .sessions_by_bridge_id
                        .get(&matched_bid)
                        .cloned();
                    if let Some(session) = maybe_sess {
                        // Atomically claim the WaitingTool session and snapshot yielded_tool_ids under one lock
                        // so neither a concurrent retry nor a spawned flush_tool_batch can race with resume_tool_turn.
                        let claimed = {
                            let mut s = session.inner.lock().unwrap();
                            if !s.closed
                                && s.prompt_in_flight
                                && s.state == SessionState::WaitingTool
                                && s.active_writer.is_none()
                                && !s.resuming_tool
                            {
                                s.state = SessionState::Switching;
                                s.resuming_tool = true;
                                let yielded_ids = std::mem::take(&mut s.yielded_tool_ids);
                                let base_tokens = if s.last_acp_used_tokens > 0 {
                                    s.last_acp_used_tokens
                                } else {
                                    s.estimated_seed_tokens.max(1)
                                };
                                Some((s.bridge_id.clone(), yielded_ids, base_tokens))
                            } else {
                                None
                            }
                        };
                        if let Some((bridge_id, yielded_ids, base_tokens)) = claimed {
                            self.state.lock().unwrap().metrics.tool_resumes += 1;
                            let tools = filter_tools_for_choice(body.get("tools"), tool_choice.as_ref());
                            let tools_hash = hash_mcp_tools(&tools);
                            let delta_tokens: u64 = messages[tool_turn.user_msg_index..]
                                .iter()
                                .map(|m| estimate_content_tokens(m.get("content")))
                                .sum();
                            let (writer, resp_rx) = AnthropicResponseWriter::new(
                                requested_model,
                                stream,
                                thinking_enabled,
                                base_tokens + delta_tokens,
                            );
                            let mut early_guard = EarlyDisconnectGuard::new(
                                Arc::clone(self),
                                Some(Arc::clone(&session)),
                                Some(writer.id),
                            );
                            self.resume_tool_turn(
                                &session,
                                bridge_id,
                                yielded_ids,
                                Arc::clone(&writer),
                                tool_turn.tool_results,
                                tool_turn.extra_text,
                                messages,
                                tools,
                                tools_hash,
                            );
                            let resp = await_writer_response(resp_rx).await;
                            early_guard.disarm();
                            return resp;
                        }
                    }
                }
            }
        }

        let model = self.resolve_model(Some(&requested_model));
        let ephemeral = side_query.ephemeral;
        let tools = if side_query.suppress_tools {
            Vec::new()
        } else {
            filter_tools_for_choice(body.get("tools"), tool_choice.as_ref())
        };
        let system_text = if side_query.strip_system {
            String::new()
        } else {
            extract_system_text(body.get("system"))
        };
        let estimated_input_tokens = if side_query.max_prompt_bytes.is_some() {
            4096
        } else {
            estimate_tokens(&body)
        };

        let core_config = CoreConfig {
            system_hash: hash_str(&system_text),
            has_tools: !tools.is_empty(),
            tool_choice_hash: hash_value(tool_choice.as_ref().unwrap_or(&Value::Null)),
            metadata_session_id: extract_metadata_session_id(&body),
        };
        let tools_hash = hash_mcp_tools(&tools);

        let (writer, resp_rx) = AnthropicResponseWriter::new(
            requested_model.clone(),
            stream,
            thinking_enabled,
            estimated_input_tokens,
        );

        let (prefix_fp, continuation_split_idx) = if !ephemeral {
            if let Some((prefix, _)) = split_continuation_prefix(&messages) {
                (compute_conversation_fingerprint(prefix), Some(prefix.len()))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let mut resume_candidate: Option<PersistedSessionRecord> = None;
        let mut resume_match_type = MatchType::Exact;

        // 2. Reuse a warm idle ACP session if the conversation prefix (exact or microcompaction tail) matches.
        if let Some(ref fp) = prefix_fp {
            if let Some((warm_session, match_type)) = self.claim_warm_idle_session(fp, &core_config, &tools_hash) {
                let (tools_changed, acp_id_opt, mcp_name, last_used, current_model) = {
                    let s = warm_session.inner.lock().unwrap();
                    (
                        s.tools_hash != tools_hash,
                        s.acp_session_id.clone(),
                        s.mcp_name.clone(),
                        s.last_acp_used_tokens,
                        s.model.clone(),
                    )
                };

                if tools_changed {
                    if let Some(acp_id) = acp_id_opt {
                        resume_candidate = Some(PersistedSessionRecord {
                            acp_session_id: acp_id,
                            mcp_name,
                            model: current_model,
                            system_hash: core_config.system_hash.clone(),
                            has_tools: core_config.has_tools,
                            tool_choice_hash: core_config.tool_choice_hash.clone(),
                            tools_hash: tools_hash.clone(),
                            metadata_session_id: core_config.metadata_session_id.clone(),
                            root_anchor_hash: fp.root_anchor_hash.clone(),
                            tail_anchor_hash: fp.tail_anchor_hash.clone(),
                            msg_count: fp.msg_count,
                            updated_at: now_ms(),
                            last_acp_used_tokens: last_used,
                        });
                        resume_match_type = match_type;
                    }
                    self.destroy_session_async(&warm_session, "Refreshing MCP tool schema", true)
                        .await;
                } else {
                    let mut switch_ok = true;
                    if current_model != model {
                        let acp_id = acp_id_opt.unwrap_or_default();
                        let mut switch_guard = SwitchCancelGuard {
                            router: Arc::clone(self),
                            session: Arc::clone(&warm_session),
                            disarmed: false,
                        };
                        let acp_clone = Arc::clone(&self.acp);
                        let model_clone = model.clone();
                        let default_model = self.config.default_model.clone();
                        let switched = acp_clone
                            .set_model(&acp_id, &model_clone, &default_model)
                            .await;
                        switch_guard.disarmed = true;
                        match switched {
                            Ok(new_model) => {
                                let mut s = warm_session.inner.lock().unwrap();
                                s.model = new_model.unwrap_or_else(|| model.clone());
                            }
                            Err(err) => {
                                eprintln!("[router] set_model on warm session failed: {err}");
                                self.store.invalidate_by_acp_id(&acp_id);
                                self.destroy_session_async(&warm_session, "Model switch failed", false)
                                    .await;
                                switch_ok = false;
                            }
                        }
                    }

                    let is_closed = warm_session.inner.lock().unwrap().closed;
                    if switch_ok && !is_closed {
                        {
                            let mut st = self.state.lock().unwrap();
                            match match_type {
                                MatchType::Tail => st.metrics.warm_tail_hits += 1,
                                MatchType::Exact => st.metrics.warm_hits += 1,
                            }
                        }
                        let trailing = &messages[continuation_split_idx.unwrap()..];
                        let prompt_blocks = trailing_messages_to_acp_blocks(trailing);
                        let delta_tokens: u64 = trailing
                            .iter()
                            .map(|m| estimate_content_tokens(m.get("content")))
                            .sum();
                        let base_tokens = {
                            let s = warm_session.inner.lock().unwrap();
                            if s.last_acp_used_tokens > 0 {
                                s.last_acp_used_tokens
                            } else {
                                s.estimated_seed_tokens
                            }
                        };
                        if base_tokens > 0 {
                            writer.set_estimated_input_tokens(base_tokens + delta_tokens);
                        }
                        let mut early_guard = EarlyDisconnectGuard::new(
                            Arc::clone(self),
                            Some(Arc::clone(&warm_session)),
                            Some(writer.id),
                        );
                        self.run_prompt_turn(&warm_session, Arc::clone(&writer), prompt_blocks, messages);
                        let resp = await_writer_response(resp_rx).await;
                        early_guard.disarm();
                        return resp;
                    }
                }
            }
        }

        // 2.5. Reconnect a persisted `agy acp` session from disk via `session/resume`.
        if let Some(ref fp) = prefix_fp {
            let persisted = match resume_candidate {
                Some(rec) => Some((rec, resume_match_type)),
                None => self.store.find(fp, &core_config),
            };

            if let Some((rec, match_type)) = persisted {
                let can_try_resume = {
                    let mut st = self.state.lock().unwrap();
                    if !rec.acp_session_id.is_empty()
                        && !st.sessions_by_acp_id.contains_key(&rec.acp_session_id)
                        && !st.resuming_acp_ids.contains(&rec.acp_session_id)
                    {
                        st.resuming_acp_ids.insert(rec.acp_session_id.clone());
                        true
                    } else {
                        false
                    }
                };

                if can_try_resume {
                    let acp_id = rec.acp_session_id.clone();
                    let _resuming_guard = ResumingAcpGuard {
                        router: Arc::clone(self),
                        acp_id: acp_id.clone(),
                    };
                    let resume_res = self
                        .resume_persisted_session(&rec, &model, &core_config, &tools_hash, &tools)
                        .await;
                    drop(_resuming_guard);

                    match resume_res {
                        Ok(resumed_session) => {
                            {
                                let mut st = self.state.lock().unwrap();
                                match match_type {
                                    MatchType::Tail => st.metrics.resume_tail_hits += 1,
                                    MatchType::Exact => st.metrics.resume_hits += 1,
                                }
                            }
                            let trailing = &messages[continuation_split_idx.unwrap()..];
                            let prompt_blocks = trailing_messages_to_acp_blocks(trailing);
                            let delta_tokens: u64 = trailing
                                .iter()
                                .map(|m| estimate_content_tokens(m.get("content")))
                                .sum();
                            let base_tokens = resumed_session.inner.lock().unwrap().last_acp_used_tokens;
                            if base_tokens > 0 {
                                writer.set_estimated_input_tokens(base_tokens + delta_tokens);
                            }
                            let mut early_guard = EarlyDisconnectGuard::new(
                                Arc::clone(self),
                                Some(Arc::clone(&resumed_session)),
                                Some(writer.id),
                            );
                            self.run_prompt_turn(
                                &resumed_session,
                                Arc::clone(&writer),
                                prompt_blocks,
                                messages,
                            );
                            let resp = await_writer_response(resp_rx).await;
                            early_guard.disarm();
                            return resp;
                        }
                        Err(err) => {
                            eprintln!(
                                "[router] session/resume failed for {acp_id}, falling back to fresh session: {err}"
                            );
                            self.store.delete_by_prefix_hash(&fp.exact_prefix_hash);
                            self.store.invalidate_by_acp_id(&acp_id);
                        }
                    }
                }
            }
        }

        // 3. Brand-new ACP session (new chat, subagent, fork, ephemeral side-query, or legacy hot-swap).
        {
            let mut st = self.state.lock().unwrap();
            if ephemeral {
                st.metrics.ephemeral_queries += 1;
            } else {
                st.metrics.cold_starts += 1;
            }
        }

        let bridge_id = self.generate_bridge_id();
        let planned_overflow_path = self.config.overflow_dir.join(format!("{bridge_id}.md"));
        let planned_overflow_str = planned_overflow_path.to_string_lossy().into_owned();

        let plan = plan_initial_acp_transfer(
            &messages,
            &system_text,
            side_query.max_prompt_bytes.unwrap_or(MAX_INITIAL_PROMPT_BYTES),
            SEED_CHUNK_BYTES,
            if ephemeral { 0 } else { self.config.max_seed_chunks },
            if ephemeral {
                None
            } else {
                Some(planned_overflow_str.as_str())
            },
        );

        let needs_seeding = !plan.seed_chunks.is_empty();
        if needs_seeding {
            self.state.lock().unwrap().metrics.seeded_starts += 1;
        }
        let initial_model = if needs_seeding {
            self.resolve_seed_model(&model)
        } else {
            model.clone()
        };
        let fallback_model = if needs_seeding {
            model.clone()
        } else {
            self.config.default_model.clone()
        };

        let session = match self
            .create_session(
                bridge_id,
                &initial_model,
                &fallback_model,
                &core_config,
                &tools_hash,
                ephemeral,
                &tools,
                tool_choice.as_ref(),
                !needs_seeding,
                needs_seeding,
            )
            .await
        {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[router] session/new failed: {err}");
                return error_response(
                    StatusCode::BAD_GATEWAY,
                    "api_error",
                    &format!("agy acp session/new failed: {err}"),
                );
            }
        };

        if let Some(archive_text) = plan.overflow_archive_text.clone() {
            let path_for_io = planned_overflow_path.clone();
            let write_res = tokio::task::spawn_blocking(move || {
                write_private_file(&path_for_io, archive_text.as_bytes())
            })
            .await;
            match write_res {
                Ok(Ok(())) => {
                    let mut s = session.inner.lock().unwrap();
                    if s.closed {
                        drop(s);
                        let _ = fs::remove_file(&planned_overflow_path);
                    } else {
                        s.overflow_file_path = Some(planned_overflow_path);
                    }
                }
                Ok(Err(err)) => {
                    eprintln!("[router] failed to write overflow archive: {err}");
                }
                Err(err) => {
                    eprintln!("[router] overflow archive write task failed: {err}");
                }
            }
        }

        let mut all_planned = Vec::new();
        for chunk in &plan.seed_chunks {
            all_planned.extend(chunk.iter().cloned());
        }
        all_planned.extend(plan.final_blocks.iter().cloned());
        let seed_tokens = estimate_acp_prompt_tokens(&all_planned, &tools);
        session.inner.lock().unwrap().estimated_seed_tokens = seed_tokens;
        writer.set_estimated_input_tokens(seed_tokens);

        let mut early_guard = EarlyDisconnectGuard::new(
            Arc::clone(self),
            Some(Arc::clone(&session)),
            Some(writer.id),
        );

        if needs_seeding {
            self.spawn_cold_seeded_turn(
                Arc::clone(&session),
                Arc::clone(&writer),
                plan,
                messages,
                tools,
                requested_model,
                seed_tokens,
            );
        } else {
            self.run_prompt_turn(&session, Arc::clone(&writer), plan.final_blocks, messages);
        }

        let resp = await_writer_response(resp_rx).await;
        early_guard.disarm();
        resp
    }

    fn generate_bridge_id(&self) -> String {
        let st = self.state.lock().unwrap();
        for _ in 0..8 {
            let candidate = random_hex(24);
            let mcp_name = format!("cc_{}", &candidate[..8]);
            let collision = st.sessions_by_bridge_id.values().any(|s| {
                let inner = s.inner.lock().unwrap();
                !inner.closed && inner.mcp_name == mcp_name
            });
            if !collision {
                return candidate;
            }
        }
        random_hex(24)
    }

    /// Atomically find and claim a warm idle session (transitioning it out of `Idle` so
    /// two concurrent requests can never claim the same warm session!).
    fn claim_warm_idle_session(
        &self,
        prefix_fp: &ConversationFingerprint,
        core: &CoreConfig,
        tools_hash: &str,
    ) -> Option<(Arc<BridgeSession>, MatchType)> {
        let candidates: Vec<Arc<BridgeSession>> = self
            .state
            .lock()
            .unwrap()
            .sessions_by_bridge_id
            .values()
            .cloned()
            .collect();

        let mut best_tail: Option<(Arc<BridgeSession>, u64)> = None;
        for sess in candidates {
            let mut s = sess.inner.lock().unwrap();
            if s.closed || s.state != SessionState::Idle || s.ephemeral {
                continue;
            }
            if !matches_session_core(&s, core) {
                continue;
            }
            let Some(ref fp) = s.last_completed_fingerprint else {
                continue;
            };
            if fp.exact_prefix_hash == prefix_fp.exact_prefix_hash {
                // Claim immediately while holding session lock!
                s.state = if s.tools_hash != tools_hash {
                    SessionState::Switching
                } else {
                    SessionState::Switching
                };
                drop(s);
                return Some((sess, MatchType::Exact));
            }
            if prefix_fp.msg_count > 0
                && fp.msg_count == prefix_fp.msg_count
                && !fp.root_anchor_hash.is_empty()
                && fp.root_anchor_hash == prefix_fp.root_anchor_hash
                && !fp.tail_anchor_hash.is_empty()
                && fp.tail_anchor_hash == prefix_fp.tail_anchor_hash
            {
                if best_tail
                    .as_ref()
                    .map(|(_, ts)| s.last_activity_at > *ts)
                    .unwrap_or(true)
                {
                    let ts = s.last_activity_at;
                    drop(s);
                    best_tail = Some((sess, ts));
                }
            }
        }

        if let Some((sess, _)) = best_tail {
            let mut s = sess.inner.lock().unwrap();
            if !s.closed && s.state == SessionState::Idle {
                s.state = SessionState::Switching;
                drop(s);
                return Some((sess, MatchType::Tail));
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    async fn create_session(
        self: &Arc<Self>,
        bridge_id: String,
        model: &str,
        fallback_model: &str,
        core: &CoreConfig,
        tools_hash: &str,
        ephemeral: bool,
        tools: &[Value],
        tool_choice: Option<&Value>,
        allow_tools_on_start: bool,
        seeding: bool,
    ) -> Result<Arc<BridgeSession>, String> {
        {
            let mut st = self.state.lock().unwrap();
            if st.shutting_down {
                return Err("Bridge is shutting down".into());
            }
            st.in_flight_creates += 1;
        }
        let _create_count_guard = InFlightCreateGuard {
            router: Arc::clone(self),
        };
        if !ephemeral {
            self.evict_excess_idle_sessions();
        }

        let mcp_name = format!("cc_{}", &bridge_id[..8]);
        let session = BridgeSession::new(
            bridge_id.clone(),
            mcp_name.clone(),
            model.to_string(),
            core,
            tools_hash.to_string(),
            ephemeral,
        );

        let mcp_url = if !tools.is_empty() {
            let router_weak = Arc::downgrade(self);
            let sess_weak = Arc::downgrade(&session);
            Some(self.broker.register_session(
                &bridge_id,
                tools,
                &mcp_name,
                Arc::new(move |tc| {
                    if let (Some(r), Some(s)) = (router_weak.upgrade(), sess_weak.upgrade()) {
                        r.on_broker_tool_call(&s, tc);
                    }
                }),
            ))
        } else {
            None
        };

        let system_append = build_acp_system_append(tools, tool_choice, &mcp_name);
        let allowed_tool_names: Vec<String> = if allow_tools_on_start {
            tools
                .iter()
                .filter_map(|t| t.get("name").and_then(Value::as_str).map(String::from))
                .collect()
        } else {
            Vec::new()
        };

        // Run session/new in a cancellation-safe spawned task so if the HTTP client disconnects
        // mid-session/new, the spawned task immediately closes the ACP session instead of leaking it.
        let aborted = Arc::new(AtomicBool::new(false));
        let mut cancel_guard = CreateCancelGuard {
            aborted: Arc::clone(&aborted),
            broker: Arc::clone(&self.broker),
            bridge_id: bridge_id.clone(),
            has_mcp: mcp_url.is_some(),
            disarmed: false,
        };

        let acp = Arc::clone(&self.acp);
        let broker = Arc::clone(&self.broker);
        let cwd = self.config.sandbox_cwd.clone();
        let model_owned = model.to_string();
        let fallback_owned = fallback_model.to_string();
        let mcp_name_owned = mcp_name.clone();
        let bridge_id_owned = bridge_id.clone();
        let aborted_clone = Arc::clone(&aborted);
        let has_mcp = mcp_url.is_some();

        let join_res = tokio::spawn(async move {
            let res = acp
                .new_session(
                    &cwd,
                    mcp_url.as_deref(),
                    &mcp_name_owned,
                    Some(&system_append),
                    Some(&model_owned),
                    Some(&fallback_owned),
                    &allowed_tool_names,
                    seeding,
                )
                .await;
            if aborted_clone.load(Ordering::Acquire) {
                if let Ok((sid, _)) = res {
                    acp.close_session(&sid).await;
                }
                if has_mcp {
                    broker.unregister_session(&bridge_id_owned, "Client disconnected");
                }
                return Err("Client disconnected".to_string());
            }
            res.map_err(|e| e.message)
        })
        .await;

        cancel_guard.disarmed = true;

        let (acp_session_id, current_model_id) = match join_res {
            Ok(Ok(pair)) => pair,
            Ok(Err(msg)) => {
                if has_mcp {
                    self.broker
                        .unregister_session(&bridge_id, "Failed to create ACP session");
                }
                return Err(msg);
            }
            Err(err) => {
                if has_mcp {
                    self.broker
                        .unregister_session(&bridge_id, "Failed to create ACP session");
                }
                return Err(format!("session/new task failed: {err}"));
            }
        };

        if self.state.lock().unwrap().shutting_down {
            if has_mcp {
                self.broker
                    .unregister_session(&bridge_id, "Bridge shutting down");
            }
            self.acp.close_session(&acp_session_id).await;
            return Err("Bridge is shutting down".into());
        }

        {
            let mut s = session.inner.lock().unwrap();
            s.acp_session_id = Some(acp_session_id.clone());
            s.model = current_model_id.unwrap_or_else(|| model.to_string());
            s.last_activity_at = now_ms();
            // Keep state = Creating until run_prompt_turn / spawn_cold_seeded_turn starts so eviction/GC cannot kill a brand-new session.
        }
        {
            let mut st = self.state.lock().unwrap();
            st.sessions_by_bridge_id
                .insert(bridge_id, Arc::clone(&session));
            st.sessions_by_acp_id
                .insert(acp_session_id, Arc::clone(&session));
        }
        Ok(session)
    }

    async fn resume_persisted_session(
        self: &Arc<Self>,
        persisted: &PersistedSessionRecord,
        model: &str,
        core: &CoreConfig,
        tools_hash: &str,
        tools: &[Value],
    ) -> Result<Arc<BridgeSession>, String> {
        {
            let mut st = self.state.lock().unwrap();
            if st.shutting_down {
                return Err("Bridge is shutting down".into());
            }
            st.in_flight_creates += 1;
        }
        let _create_count_guard = InFlightCreateGuard {
            router: Arc::clone(self),
        };
        self.evict_excess_idle_sessions();

        let bridge_id = self.generate_bridge_id();
        let mcp_name = if !persisted.mcp_name.is_empty() {
            persisted.mcp_name.clone()
        } else {
            format!("cc_{}", &bridge_id[..8])
        };

        let session = BridgeSession::new(
            bridge_id.clone(),
            mcp_name.clone(),
            model.to_string(),
            core,
            tools_hash.to_string(),
            false,
        );
        session.inner.lock().unwrap().last_acp_used_tokens = persisted.last_acp_used_tokens;

        let mcp_url = if !tools.is_empty() {
            let router_weak = Arc::downgrade(self);
            let sess_weak = Arc::downgrade(&session);
            Some(self.broker.register_session(
                &bridge_id,
                tools,
                &mcp_name,
                Arc::new(move |tc| {
                    if let (Some(r), Some(s)) = (router_weak.upgrade(), sess_weak.upgrade()) {
                        r.on_broker_tool_call(&s, tc);
                    }
                }),
            ))
        } else {
            None
        };

        let allowed_tool_names: Vec<String> = tools
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str).map(String::from))
            .collect();

        let aborted = Arc::new(AtomicBool::new(false));
        let mut cancel_guard = CreateCancelGuard {
            aborted: Arc::clone(&aborted),
            broker: Arc::clone(&self.broker),
            bridge_id: bridge_id.clone(),
            has_mcp: mcp_url.is_some(),
            disarmed: false,
        };

        let acp = Arc::clone(&self.acp);
        let broker = Arc::clone(&self.broker);
        let cwd = self.config.sandbox_cwd.clone();
        let persisted_id = persisted.acp_session_id.clone();
        let model_owned = model.to_string();
        let fallback_owned = self.config.default_model.clone();
        let mcp_name_owned = mcp_name.clone();
        let bridge_id_owned = bridge_id.clone();
        let aborted_clone = Arc::clone(&aborted);
        let has_mcp = mcp_url.is_some();

        let join_res = tokio::spawn(async move {
            let res = acp
                .resume_session(
                    &persisted_id,
                    &cwd,
                    mcp_url.as_deref(),
                    &mcp_name_owned,
                    Some(&model_owned),
                    Some(&fallback_owned),
                    &allowed_tool_names,
                )
                .await;
            if aborted_clone.load(Ordering::Acquire) {
                if let Ok((sid, _)) = res {
                    acp.close_session(&sid).await;
                }
                if has_mcp {
                    broker.unregister_session(&bridge_id_owned, "Client disconnected");
                }
                return Err("Client disconnected".to_string());
            }
            res.map_err(|e| e.message)
        })
        .await;

        cancel_guard.disarmed = true;

        let (acp_session_id, current_model_id) = match join_res {
            Ok(Ok(pair)) => pair,
            Ok(Err(msg)) => {
                if has_mcp {
                    self.broker
                        .unregister_session(&bridge_id, "Failed to resume ACP session");
                }
                return Err(msg);
            }
            Err(err) => {
                if has_mcp {
                    self.broker
                        .unregister_session(&bridge_id, "Failed to resume ACP session");
                }
                return Err(format!("session/resume task failed: {err}"));
            }
        };

        if self.state.lock().unwrap().shutting_down {
            if has_mcp {
                self.broker
                    .unregister_session(&bridge_id, "Bridge shutting down");
            }
            self.acp.close_session(&acp_session_id).await;
            return Err("Bridge is shutting down".into());
        }

        {
            let mut s = session.inner.lock().unwrap();
            s.acp_session_id = Some(acp_session_id.clone());
            s.model = current_model_id.unwrap_or_else(|| model.to_string());
            s.last_activity_at = now_ms();
            // Keep state = Creating until run_prompt_turn / spawn_cold_seeded_turn starts so eviction/GC cannot kill a brand-new session.
        }
        {
            let mut st = self.state.lock().unwrap();
            st.sessions_by_bridge_id
                .insert(bridge_id, Arc::clone(&session));
            st.sessions_by_acp_id
                .insert(acp_session_id, Arc::clone(&session));
        }
        Ok(session)
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_cold_seeded_turn(
        self: &Arc<Self>,
        session: Arc<BridgeSession>,
        writer: Arc<AnthropicResponseWriter>,
        plan: InitialTransferPlan,
        messages: Vec<Value>,
        tools: Vec<Value>,
        requested_model: String,
        seed_tokens: u64,
    ) {
        let writer_id = writer.id;
        let router_weak = Arc::downgrade(self);
        let sess_weak = Arc::downgrade(&session);
        writer.set_on_disconnect(move || {
            if let (Some(r), Some(s)) = (router_weak.upgrade(), sess_weak.upgrade()) {
                r.on_client_disconnect(&s, writer_id, "Client disconnected during seeding");
            }
        });

        {
            let mut s = session.inner.lock().unwrap();
            if s.closed {
                drop(s);
                writer.fail(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "api_error",
                    "Session closed before seeding started",
                );
                return;
            }
            s.state = SessionState::Seeding;
            s.active_writer = Some(Arc::clone(&writer));
            s.active_req_messages = None;
            s.last_activity_at = now_ms();
        }

        // Start SSE stream immediately so keepalive pings prevent client timeouts while seeding chunks.
        if writer.is_stream() {
            writer.start(Some(seed_tokens));
        }

        let router = Arc::clone(self);
        tokio::spawn(async move {
            let acp_id = match session.inner.lock().unwrap().acp_session_id.clone() {
                Some(id) => id,
                None => return,
            };

            for chunk in plan.seed_chunks {
                if session.inner.lock().unwrap().closed {
                    return;
                }
                session.inner.lock().unwrap().prompt_in_flight = true;
                let seed_res = router.acp.prompt(&acp_id, chunk).await;
                {
                    let mut s = session.inner.lock().unwrap();
                    s.prompt_in_flight = false;
                    s.last_activity_at = now_ms();
                    if s.closed {
                        return;
                    }
                }
                match seed_res {
                    Ok(res) => {
                        if res.get("stopReason").and_then(Value::as_str) == Some("cancelled") {
                            router.abort_session(&session, "Seeding prompt cancelled");
                            return;
                        }
                        if let Some(u) = TurnUsage::from_acp_json(res.get("usage")) {
                            let mut s = session.inner.lock().unwrap();
                            if s.last_acp_used_tokens == 0 {
                                let fb = u.prompt_sum() + u.output_tokens.unwrap_or(0);
                                if fb > 0 {
                                    s.last_acp_used_tokens = fb;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        eprintln!("[router] multi-turn seeding failed: {err}");
                        {
                            let mut s = session.inner.lock().unwrap();
                            s.active_req_messages = None;
                            if let Some(w) = s.active_writer.take() {
                                if !w.is_finished() {
                                    w.fail(
                                        StatusCode::BAD_GATEWAY,
                                        "api_error",
                                        &format!("ACP context seeding failed: {err}"),
                                    );
                                }
                            }
                        }
                        router.abort_session(&session, "Seeding failed");
                        return;
                    }
                }
            }

            // Restore full tool permissions and switch from fast seed model to requested target model.
            let mcp_name = {
                let s = session.inner.lock().unwrap();
                if s.closed {
                    return;
                }
                s.mcp_name.clone()
            };
            let tool_names: Vec<String> = tools
                .iter()
                .filter_map(|t| t.get("name").and_then(Value::as_str).map(String::from))
                .collect();
            router
                .acp
                .set_session_allowed_tools(&acp_id, &tool_names, Some(&mcp_name), false);

            let target_model = router.resolve_model(Some(&requested_model));
            let cur_model = session.inner.lock().unwrap().model.clone();
            if cur_model != target_model {
                match router
                    .acp
                    .set_model(&acp_id, &target_model, &router.config.default_model)
                    .await
                {
                    Ok(switched) => {
                        session.inner.lock().unwrap().model =
                            switched.unwrap_or_else(|| target_model.clone());
                    }
                    Err(err) => {
                        eprintln!("[router] post-seeding set_model failed: {err}");
                        {
                            let mut s = session.inner.lock().unwrap();
                            s.active_req_messages = None;
                            if let Some(w) = s.active_writer.take() {
                                if !w.is_finished() {
                                    w.fail(
                                        StatusCode::BAD_GATEWAY,
                                        "api_error",
                                        &format!("ACP context seeding failed: {err}"),
                                    );
                                }
                            }
                        }
                        router.abort_session(&session, "Seeding failed");
                        return;
                    }
                }
            }

            if session.inner.lock().unwrap().closed {
                return;
            }
            let last_used = session.inner.lock().unwrap().last_acp_used_tokens;
            if !writer.is_started() && last_used > 0 {
                writer.set_estimated_input_tokens(last_used);
            }

            router.run_prompt_turn(&session, writer, plan.final_blocks, messages);
        });
    }

    fn attach_writer(
        self: &Arc<Self>,
        session: &Arc<BridgeSession>,
        writer: Arc<AnthropicResponseWriter>,
        messages: Vec<Value>,
    ) -> bool {
        let already_started = writer.is_started();
        {
            let s = session.inner.lock().unwrap();
            let has_other_writer = s.active_writer.as_ref().is_some_and(|w| w.id != writer.id);
            if s.closed || has_other_writer {
                return false;
            }
        }

        if !already_started {
            let writer_id = writer.id;
            let router_weak = Arc::downgrade(self);
            let sess_weak = Arc::downgrade(session);
            writer.set_on_disconnect(move || {
                if let (Some(r), Some(s)) = (router_weak.upgrade(), sess_weak.upgrade()) {
                    r.on_client_disconnect(&s, writer_id, "Client disconnected");
                }
            });

            // Start SSE stream before publishing `active_writer`, then drain `buffered_updates` in strict FIFO
            // order so concurrent `on_acp_update` calls can never overtake buffered chunks.
            writer.start(None);
        }

        let mut msgs_opt = Some(messages);
        loop {
            let queued = {
                let mut s = session.inner.lock().unwrap();
                let has_other_writer = s.active_writer.as_ref().is_some_and(|w| w.id != writer.id);
                if s.closed || has_other_writer {
                    return false;
                }
                if s.buffered_updates.is_empty() {
                    s.active_writer = Some(Arc::clone(&writer));
                    s.active_req_messages = msgs_opt.take();
                    s.state = SessionState::Streaming;
                    s.last_activity_at = now_ms();
                    return true;
                }
                std::mem::take(&mut s.buffered_updates)
            };
            for u in queued {
                apply_update_to_writer(&writer, &u);
            }
        }
    }

    fn run_prompt_turn(
        self: &Arc<Self>,
        session: &Arc<BridgeSession>,
        writer: Arc<AnthropicResponseWriter>,
        prompt_blocks: Vec<Value>,
        messages: Vec<Value>,
    ) {
        let acp_id = {
            let mut s = session.inner.lock().unwrap();
            s.last_completed_fingerprint = None;
            s.buffered_updates.clear();
            s.pending_tool_batch.clear();
            s.yielded_tool_ids.clear();
            if !s.ephemeral {
                if let Some(ref aid) = s.acp_session_id {
                    self.store.invalidate_by_acp_id(aid);
                }
            }
            s.acp_session_id.clone()
        };

        let Some(acp_id) = acp_id else {
            writer.fail(StatusCode::BAD_GATEWAY, "api_error", "Missing ACP session ID");
            self.destroy_session(session, "Missing ACP session ID", false);
            return;
        };

        if !self.attach_writer(session, Arc::clone(&writer), messages) {
            if !writer.is_finished() {
                writer.fail(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "api_error",
                    "Session closed before prompt turn started",
                );
            }
            return;
        }

        session.inner.lock().unwrap().prompt_in_flight = true;

        let router = Arc::clone(self);
        let sess = Arc::clone(session);
        tokio::spawn(async move {
            let result = router.acp.prompt(&acp_id, prompt_blocks).await;
            match result {
                Ok(res) => {
                    let (writer_opt, bridge_id, acp_used, ephemeral) = {
                        let mut s = sess.inner.lock().unwrap();
                        s.prompt_in_flight = false;
                        s.last_activity_at = now_ms();
                        if s.closed {
                            return;
                        }
                        s.pending_tool_batch.clear();
                        s.yielded_tool_ids.clear();
                        s.buffered_updates.clear();
                        (
                            s.active_writer.take(),
                            s.bridge_id.clone(),
                            s.last_acp_used_tokens,
                            s.ephemeral,
                        )
                    };

                    router
                        .broker
                        .reject_pending_tools(&bridge_id, "Prompt completed");

                    let Some(w) = writer_opt else {
                        router.destroy_session(&sess, "Prompt ended without active writer", false);
                        return;
                    };
                    if w.is_finished() {
                        router.destroy_session(&sess, "Prompt ended without active writer", false);
                        return;
                    }

                    let raw_stop = res.get("stopReason").and_then(Value::as_str).unwrap_or("");
                    if raw_stop == "cancelled" {
                        w.fail(
                            StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_GATEWAY),
                            "api_error",
                            "Session prompt cancelled",
                        );
                        router.destroy_session(&sess, "Cancelled", false);
                        return;
                    }

                    let stop_reason = map_stop_reason(raw_stop);
                    let raw_usage = TurnUsage::from_acp_json(res.get("usage"));
                    let normalized = normalize_turn_usage(raw_usage, acp_used, w.output_chars());
                    if acp_used == 0 {
                        if let Some(ref u) = normalized {
                            let fb = u.prompt_sum() + u.output_tokens.unwrap_or(0);
                            if fb > 0 {
                                sess.inner.lock().unwrap().last_acp_used_tokens = fb;
                            }
                        }
                    }

                    // Finish writer FIRST so collected assistant blocks include final text/thinking/empty fallback.
                    let assistant_blocks = w.finish(stop_reason, normalized);

                    // Release full messages[] immediately so idle sessions never retain multi-MB request arrays.
                    let req_messages = sess.inner.lock().unwrap().active_req_messages.take();

                    if ephemeral {
                        sess.inner.lock().unwrap().state = SessionState::Idle;
                        router.destroy_session(&sess, "Ephemeral query completed", true);
                        return;
                    }

                    if stop_reason == "end_turn" {
                        if let Some(mut full_history) = req_messages {
                            full_history.push(json!({
                                "role": "assistant",
                                "content": assistant_blocks,
                            }));
                            if let Some(fp) = compute_conversation_fingerprint(&full_history) {
                                let record = {
                                    let mut s = sess.inner.lock().unwrap();
                                    s.last_completed_fingerprint = Some(fp.clone());
                                    s.acp_session_id.as_ref().map(|aid| PersistedSessionRecord {
                                        acp_session_id: aid.clone(),
                                        mcp_name: s.mcp_name.clone(),
                                        model: s.model.clone(),
                                        system_hash: s.system_hash.clone(),
                                        has_tools: s.has_tools,
                                        tool_choice_hash: s.tool_choice_hash.clone(),
                                        tools_hash: s.tools_hash.clone(),
                                        metadata_session_id: s.metadata_session_id.clone(),
                                        root_anchor_hash: fp.root_anchor_hash.clone(),
                                        tail_anchor_hash: fp.tail_anchor_hash.clone(),
                                        msg_count: fp.msg_count,
                                        updated_at: now_ms(),
                                        last_acp_used_tokens: s.last_acp_used_tokens,
                                    })
                                };
                                if let Some(rec) = record {
                                    router.store.save(&fp, rec);
                                }
                            }
                        }
                    }
                    let mut s = sess.inner.lock().unwrap();
                    if !s.closed {
                        s.state = SessionState::Idle;
                    }
                }
                Err(err) => {
                    let writer_opt = {
                        let mut s = sess.inner.lock().unwrap();
                        s.prompt_in_flight = false;
                        s.active_req_messages = None;
                        s.last_activity_at = now_ms();
                        if s.closed {
                            return;
                        }
                        s.active_writer.take()
                    };
                    if let Some(w) = writer_opt {
                        if !w.is_finished() {
                            eprintln!("[router] ACP prompt error: {err}");
                            w.fail(
                                StatusCode::BAD_GATEWAY,
                                "api_error",
                                if err.message.is_empty() {
                                    "ACP prompt failed"
                                } else {
                                    &err.message
                                },
                            );
                        }
                    }
                    router.destroy_session(&sess, "Prompt failed", false);
                }
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn resume_tool_turn(
        self: &Arc<Self>,
        session: &Arc<BridgeSession>,
        bridge_id: String,
        yielded_ids: HashSet<String>,
        writer: Arc<AnthropicResponseWriter>,
        trailing_tool_results: Vec<TrailingToolResult>,
        extra_text: String,
        messages: Vec<Value>,
        tools: Vec<Value>,
        tools_hash: String,
    ) {
        // Update dynamically loaded tools (e.g. Claude Code ToolSearch) before resolving results.
        if !tools.is_empty() {
            let (acp_id_opt, mcp_name, changed) = {
                let mut s = session.inner.lock().unwrap();
                let changed = s.tools_hash != tools_hash;
                if changed {
                    s.tools_hash = tools_hash;
                }
                (s.acp_session_id.clone(), s.mcp_name.clone(), changed)
            };
            if changed {
                self.broker.update_session_tools(&bridge_id, &tools);
                if let Some(acp_id) = acp_id_opt {
                    let names: Vec<String> = tools
                        .iter()
                        .filter_map(|t| t.get("name").and_then(Value::as_str).map(String::from))
                        .collect();
                    self.acp
                        .set_session_allowed_tools(&acp_id, &names, Some(&mcp_name), false);
                }
            }
        }

        if !self.attach_writer(session, Arc::clone(&writer), messages) {
            let mut s = session.inner.lock().unwrap();
            s.resuming_tool = false;
            if !s.closed {
                s.yielded_tool_ids = yielded_ids;
                s.state = SessionState::WaitingTool;
            }
            drop(s);
            writer.fail(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "Session closed while resuming tool turn",
            );
            return;
        }

        let resolved_count = self.broker.resolve_batch_results(
            &bridge_id,
            &yielded_ids,
            &trailing_tool_results,
            &extra_text,
        );
        if resolved_count == 0 {
            writer.fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "Failed to match suspended tool_use_id",
            );
            let mut s = session.inner.lock().unwrap();
            s.active_writer = None;
            s.active_req_messages = None;
            s.resuming_tool = false;
            if !s.closed {
                s.yielded_tool_ids = yielded_ids;
                s.state = SessionState::WaitingTool;
            }
            return;
        }

        let has_queued = {
            let mut s = session.inner.lock().unwrap();
            s.resuming_tool = false;
            !s.closed && !s.pending_tool_batch.is_empty()
        };
        if has_queued {
            self.schedule_tool_batch_flush(session);
        }
    }

    fn on_broker_tool_call(self: &Arc<Self>, session: &Arc<BridgeSession>, tool_call: BrokerToolCall) {
        let (is_closed, is_seeding, should_schedule, bridge_id) = {
            let mut s = session.inner.lock().unwrap();
            if s.closed {
                return;
            }
            if s.state == SessionState::Seeding {
                (false, true, false, s.bridge_id.clone())
            } else {
                s.last_activity_at = now_ms();
                s.pending_tool_batch.push(tool_call);
                let ready_to_flush = s.active_writer.is_some() && !s.resuming_tool;
                (false, false, ready_to_flush, s.bridge_id.clone())
            }
        };
        if is_closed {
            return;
        }
        if is_seeding {
            self.broker.reject_pending_tools(
                &bridge_id,
                "Tools are disabled during context transfer; reply with ONLY OK.",
            );
            return;
        }
        if should_schedule {
            self.schedule_tool_batch_flush(session);
        }
    }

    fn schedule_tool_batch_flush(self: &Arc<Self>, session: &Arc<BridgeSession>) {
        {
            let mut s = session.inner.lock().unwrap();
            if s.closed || s.resuming_tool || s.batch_flush_scheduled || s.active_writer.is_none() {
                return;
            }
            s.batch_flush_scheduled = true;
        }
        let router = Arc::clone(self);
        let sess = Arc::clone(session);
        let delay = self.config.tool_batch_ms;
        tokio::spawn(async move {
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            } else {
                tokio::task::yield_now().await;
            }
            router.flush_tool_batch(&sess);
        });
    }

    fn flush_tool_batch(&self, session: &Arc<BridgeSession>) {
        let (writer, batch, acp_used) = {
            let mut s = session.inner.lock().unwrap();
            s.batch_flush_scheduled = false;
            if s.closed || s.resuming_tool || s.pending_tool_batch.is_empty() {
                return;
            }
            let Some(w) = s.active_writer.clone() else {
                return;
            };
            if w.is_finished() {
                return;
            }
            let batch = std::mem::take(&mut s.pending_tool_batch);
            s.yielded_tool_ids.clear();
            for tc in &batch {
                s.yielded_tool_ids.insert(tc.id.clone());
            }
            s.active_writer = None;
            s.active_req_messages = None;
            s.state = SessionState::WaitingTool;
            (w, batch, s.last_acp_used_tokens)
        };

        for tc in &batch {
            writer.write_tool_use(&tc.id, &tc.name, &tc.input);
        }
        let tool_usage = if acp_used > 0 {
            Some(TurnUsage {
                input_tokens: Some(acp_used),
                cached_read_tokens: None,
                cached_write_tokens: None,
                output_tokens: None,
            })
        } else {
            None
        };
        writer.finish("tool_use", tool_usage);
    }

    fn on_acp_update(&self, acp_sid: &str, update: &Value) {
        let session = {
            self.state
                .lock()
                .unwrap()
                .sessions_by_acp_id
                .get(acp_sid)
                .cloned()
        };
        let Some(session) = session else {
            return;
        };

        let kind = update
            .get("sessionUpdate")
            .and_then(Value::as_str)
            .unwrap_or("");
        if kind == "usage_update" {
            if let Some(used) = update.get("used").and_then(Value::as_u64) {
                if used > 0 {
                    session.inner.lock().unwrap().last_acp_used_tokens = used;
                }
            }
            return;
        }

        let writer_opt = {
            let mut s = session.inner.lock().unwrap();
            if s.closed {
                return;
            }
            if matches!(
                s.state,
                SessionState::Idle
                    | SessionState::Creating
                    | SessionState::Seeding
                    | SessionState::Switching
            ) {
                return;
            }
            s.last_activity_at = now_ms();
            if kind != "agent_thought_chunk" && kind != "agent_message_chunk" {
                return;
            }
            match s.active_writer {
                Some(ref w) if !w.is_finished() => Some(Arc::clone(w)),
                _ => {
                    s.buffered_updates.push(update.clone());
                    None
                }
            }
        };

        if let Some(w) = writer_opt {
            if !apply_update_to_writer(&w, update) {
                let mut s = session.inner.lock().unwrap();
                if !s.closed {
                    s.buffered_updates.push(update.clone());
                }
            }
        }
    }

    fn on_client_disconnect(self: &Arc<Self>, session: &Arc<BridgeSession>, writer_id: u64, reason: &str) {
        let should_abort = {
            let s = session.inner.lock().unwrap();
            if s.closed {
                false
            } else {
                match s.active_writer {
                    Some(ref w) => w.id == writer_id && !w.is_finished(),
                    None => false,
                }
            }
        };
        if should_abort {
            if reason.contains("seeding") {
                eprintln!("[router] client disconnected mid-seeding");
            } else {
                eprintln!("[router] client disconnected mid-stream");
            }
            self.abort_session(session, reason);
        }
    }

    fn abort_session(self: &Arc<Self>, session: &Arc<BridgeSession>, reason: &str) {
        let (bridge_id, acp_id_opt) = {
            let mut s = session.inner.lock().unwrap();
            if s.closed {
                return;
            }
            s.active_req_messages = None;
            (s.bridge_id.clone(), s.acp_session_id.clone())
        };
        self.broker.reject_pending_tools(&bridge_id, reason);
        if let Some(acp_id) = acp_id_opt {
            self.store.invalidate_by_acp_id(&acp_id);
        }
        // Sequence `acp.cancel` strictly before `acp.close_session` in a single task.
        self.destroy_session_inner(session, reason, false, None, true);
    }

    fn destroy_session(
        self: &Arc<Self>,
        session: &Arc<BridgeSession>,
        reason: &str,
        was_clean_idle: bool,
    ) {
        self.destroy_session_inner(session, reason, was_clean_idle, None, false);
    }

    fn destroy_session_if(
        self: &Arc<Self>,
        session: &Arc<BridgeSession>,
        reason: &str,
        was_clean_idle: bool,
        expected_state: SessionState,
    ) {
        self.destroy_session_inner(session, reason, was_clean_idle, Some(expected_state), false);
    }

    /// Synchronous teardown helper that closes ACP + broker on a background task (with strict
    /// `cancel` -> `close_session` ordering when `cancel_first` is true).
    fn destroy_session_inner(
        self: &Arc<Self>,
        session: &Arc<BridgeSession>,
        reason: &str,
        was_clean_idle: bool,
        expected_state: Option<SessionState>,
        cancel_first: bool,
    ) {
        let Some((bridge_id, acp_id_opt, actually_idle, shutting_down)) =
            self.detach_session_for_destroy(session, reason, was_clean_idle, expected_state)
        else {
            return;
        };

        // For clean idle closures, close ACP session BEFORE unregistering MCP so `agy` tears down
        // its MCP client gracefully without logging "MCP server connection closed unexpectedly".
        if actually_idle && !shutting_down && !cancel_first {
            if let Some(acp_id) = acp_id_opt {
                let acp = Arc::clone(&self.acp);
                let broker = Arc::clone(&self.broker);
                let reason_owned = reason.to_string();
                tokio::spawn(async move {
                    acp.close_session(&acp_id).await;
                    broker.unregister_session(&bridge_id, &reason_owned);
                });
                return;
            }
        }

        self.broker.unregister_session(&bridge_id, reason);
        if let Some(acp_id) = acp_id_opt {
            let acp = Arc::clone(&self.acp);
            tokio::spawn(async move {
                if cancel_first {
                    acp.cancel(&acp_id).await;
                }
                acp.close_session(&acp_id).await;
            });
        }
    }

    /// Async teardown that awaits `acp.close_session` and `broker.unregister_session` before
    /// returning — used when immediately followed by `resume_persisted_session` for the same ACP ID.
    async fn destroy_session_async(
        self: &Arc<Self>,
        session: &Arc<BridgeSession>,
        reason: &str,
        was_clean_idle: bool,
    ) {
        let Some((bridge_id, acp_id_opt, actually_idle, shutting_down)) =
            self.detach_session_for_destroy(session, reason, was_clean_idle, None)
        else {
            return;
        };

        if actually_idle && !shutting_down {
            if let Some(acp_id) = acp_id_opt {
                self.acp.close_session(&acp_id).await;
                self.broker.unregister_session(&bridge_id, reason);
                return;
            }
        }

        self.broker.unregister_session(&bridge_id, reason);
        if let Some(acp_id) = acp_id_opt {
            self.acp.close_session(&acp_id).await;
        }
    }

    fn detach_session_for_destroy(
        &self,
        session: &Arc<BridgeSession>,
        reason: &str,
        was_clean_idle: bool,
        expected_state: Option<SessionState>,
    ) -> Option<(String, Option<String>, bool, bool)> {
        let (bridge_id, acp_id_opt, writer_opt, overflow_path, actually_idle) = {
            let mut s = session.inner.lock().unwrap();
            if s.closed {
                return None;
            }
            if let Some(exp) = expected_state {
                if s.state != exp {
                    return None;
                }
            }
            let is_idle = was_clean_idle || s.state == SessionState::Idle;
            s.closed = true;
            s.state = SessionState::Closed;
            s.resuming_tool = false;
            s.pending_tool_batch.clear();
            s.yielded_tool_ids.clear();
            s.buffered_updates.clear();
            s.active_req_messages = None;
            (
                s.bridge_id.clone(),
                s.acp_session_id.clone(),
                s.active_writer.take(),
                s.overflow_file_path.take(),
                is_idle,
            )
        };

        if let Some(w) = writer_opt {
            w.clear_on_disconnect();
            if !w.is_finished() {
                w.fail(StatusCode::SERVICE_UNAVAILABLE, "api_error", reason);
            }
        }

        let shutting_down = {
            let mut st = self.state.lock().unwrap();
            st.sessions_by_bridge_id.remove(&bridge_id);
            if let Some(ref aid) = acp_id_opt {
                st.sessions_by_acp_id.remove(aid);
            }
            st.shutting_down
        };

        if let Some(path) = overflow_path {
            let _ = fs::remove_file(path);
        }

        Some((bridge_id, acp_id_opt, actually_idle, shutting_down))
    }

    fn on_acp_disconnect(self: &Arc<Self>, reason: &str) {
        let all: Vec<Arc<BridgeSession>> = self
            .state
            .lock()
            .unwrap()
            .sessions_by_bridge_id
            .values()
            .cloned()
            .collect();
        for sess in all {
            let (is_idle, acp_id, writer_opt) = {
                let s = sess.inner.lock().unwrap();
                (
                    s.state == SessionState::Idle,
                    s.acp_session_id.clone(),
                    s.active_writer.clone(),
                )
            };
            if !is_idle {
                if let Some(aid) = acp_id {
                    self.store.invalidate_by_acp_id(&aid);
                }
            }
            if let Some(w) = writer_opt {
                if !w.is_finished() {
                    w.fail(StatusCode::BAD_GATEWAY, "api_error", reason);
                }
            }
            self.destroy_session(&sess, "agy acp disconnected", false);
        }
    }

    fn evict_excess_idle_sessions(self: &Arc<Self>) {
        let mut idle: Vec<(Arc<BridgeSession>, u64)> = {
            let st = self.state.lock().unwrap();
            st.sessions_by_bridge_id
                .values()
                .filter_map(|s| {
                    let g = s.inner.lock().unwrap();
                    if !g.closed && g.state == SessionState::Idle && !g.ephemeral {
                        Some((Arc::clone(s), g.last_activity_at))
                    } else {
                        None
                    }
                })
                .collect()
        };
        idle.sort_by_key(|(_, ts)| *ts);
        let max_idle = self.config.max_idle_sessions;
        while idle.len() >= max_idle {
            let (oldest, _) = idle.remove(0);
            self.destroy_session_if(
                &oldest,
                "Idle session capacity evicted",
                true,
                SessionState::Idle,
            );
        }
    }

    fn gc_idle_sessions(self: &Arc<Self>) {
        let now = now_ms();
        let all: Vec<Arc<BridgeSession>> = self
            .state
            .lock()
            .unwrap()
            .sessions_by_bridge_id
            .values()
            .cloned()
            .collect();
        for sess in all {
            let maybe_evict = {
                let s = sess.inner.lock().unwrap();
                match s.state {
                    SessionState::Idle => {
                        if now.saturating_sub(s.last_activity_at) > self.config.idle_ttl_ms {
                            Some((SessionState::Idle, true))
                        } else {
                            None
                        }
                    }
                    SessionState::WaitingTool => {
                        if now.saturating_sub(s.last_activity_at) > self.config.waiting_tool_ttl_ms {
                            Some((SessionState::WaitingTool, false))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            };
            if let Some((expected_state, is_idle)) = maybe_evict {
                self.destroy_session_if(&sess, "Session idle timeout", is_idle, expected_state);
            }
        }
    }

    async fn maybe_recycle_acp(self: &Arc<Self>) {
        let max_sessions = self.config.acp_recycle_sessions;
        let max_mb = self.config.acp_recycle_mb;
        if max_sessions == 0 && max_mb == 0 {
            return;
        }
        if !self.acp.is_ready() {
            return;
        }
        let created = self.acp.sessions_created();
        let acp_mb = self.acp.child_footprint_mb();
        let over_sessions = max_sessions > 0 && created >= max_sessions;
        let over_mb = max_mb > 0 && acp_mb >= max_mb;
        if !over_sessions && !over_mb {
            return;
        }

        // Only recycle when ZERO non-idle sessions or resume transitions exist.
        // Detach idle sessions atomically without invalidating `sessions.json` so any
        // returning conversation seamlessly reconnects via `session/resume`.
        let detached_idle: Vec<(String, Option<PathBuf>)> = {
            let mut st = self.state.lock().unwrap();
            if st.shutting_down || !st.resuming_acp_ids.is_empty() || st.in_flight_creates > 0 {
                return;
            }
            for sess in st.sessions_by_bridge_id.values() {
                let s = sess.inner.lock().unwrap();
                if !s.closed && s.state != SessionState::Idle {
                    return;
                }
            }
            let sessions: Vec<Arc<BridgeSession>> =
                st.sessions_by_bridge_id.drain().map(|(_, v)| v).collect();
            st.sessions_by_acp_id.clear();
            let mut out = Vec::with_capacity(sessions.len());
            for sess in sessions {
                let mut s = sess.inner.lock().unwrap();
                s.closed = true;
                s.state = SessionState::Closed;
                s.active_req_messages = None;
                out.push((s.bridge_id.clone(), s.overflow_file_path.take()));
            }
            out
        };

        for (bridge_id, overflow_path) in detached_idle {
            self.broker
                .unregister_session(&bridge_id, "Recycling idle agy acp");
            if let Some(path) = overflow_path {
                let _ = fs::remove_file(path);
            }
        }

        let recycled = self
            .acp
            .recycle_if_idle(&format!(
                "recycling idle agy acp (sessions={created}, rss={acp_mb}MB)"
            ))
            .await;
        if recycled && self.config.prewarm {
            self.acp.prewarm_child();
        }
    }

    fn prune_stale_overflow_files(&self) {
        let Ok(entries) = fs::read_dir(&self.config.overflow_dir) else {
            return;
        };
        let ttl = Duration::from_millis(self.config.idle_ttl_ms.max(24 * 60 * 60 * 1000));
        let now = SystemTime::now();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            if let Ok(meta) = entry.metadata() {
                if let Ok(modified) = meta.modified() {
                    if let Ok(age) = now.duration_since(modified) {
                        if age > ttl {
                            let _ = fs::remove_file(&path);
                        }
                    }
                }
            }
        }
    }

    pub fn stats_json(&self) -> Value {
        let (total, streaming, seeding, waiting_tool, idle, metrics) = {
            let st = self.state.lock().unwrap();
            let mut streaming = 0usize;
            let mut seeding = 0usize;
            let mut waiting_tool = 0usize;
            let mut idle = 0usize;
            for sess in st.sessions_by_bridge_id.values() {
                match sess.inner.lock().unwrap().state {
                    SessionState::Streaming => streaming += 1,
                    SessionState::Seeding => seeding += 1,
                    SessionState::WaitingTool => waiting_tool += 1,
                    SessionState::Idle => idle += 1,
                    _ => {}
                }
            }
            (
                st.sessions_by_bridge_id.len(),
                streaming,
                seeding,
                waiting_tool,
                idle,
                st.metrics.clone(),
            )
        };
        json!({
            "total": total,
            "streaming": streaming,
            "seeding": seeding,
            "waitingTool": waiting_tool,
            "idle": idle,
            "persisted": self.store.size(),
            "acpReady": self.acp.is_ready(),
            "rssMb": current_footprint_mb(),
            "acpRssMb": self.acp.child_footprint_mb(),
            "acpSessionsCreated": self.acp.sessions_created(),
            "metrics": {
                "toolResumes": metrics.tool_resumes,
                "warmHits": metrics.warm_hits,
                "warmTailHits": metrics.warm_tail_hits,
                "resumeHits": metrics.resume_hits,
                "resumeTailHits": metrics.resume_tail_hits,
                "coldStarts": metrics.cold_starts,
                "seededStarts": metrics.seeded_starts,
                "ephemeralQueries": metrics.ephemeral_queries,
            }
        })
    }

    pub async fn shutdown(self: &Arc<Self>) {
        let all: Vec<Arc<BridgeSession>> = {
            let mut st = self.state.lock().unwrap();
            st.shutting_down = true;
            st.sessions_by_bridge_id.values().cloned().collect()
        };
        if let Some(h) = self.gc_task.lock().unwrap().take() {
            h.abort();
        }
        let flush_handle = self.store_flush_task.lock().unwrap().take();
        for sess in all {
            let (not_idle, acp_id) = {
                let s = sess.inner.lock().unwrap();
                (s.state != SessionState::Idle, s.acp_session_id.clone())
            };
            if not_idle {
                if let Some(aid) = acp_id {
                    self.store.invalidate_by_acp_id(&aid);
                }
            }
            self.destroy_session(&sess, "Bridge shutting down", false);
        }
        self.store.shutdown(flush_handle).await;
    }
}

async fn await_writer_response(rx: oneshot::Receiver<Response<BridgeBody>>) -> Response<BridgeBody> {
    match rx.await {
        Ok(resp) => resp,
        Err(_) => error_response(
            StatusCode::BAD_GATEWAY,
            "api_error",
            "Response stream closed unexpectedly",
        ),
    }
}

struct InFlightCreateGuard {
    router: Arc<SessionRouter>,
}

impl Drop for InFlightCreateGuard {
    fn drop(&mut self) {
        let mut st = self.router.state.lock().unwrap();
        st.in_flight_creates = st.in_flight_creates.saturating_sub(1);
    }
}

struct EarlyDisconnectGuard {
    router: Arc<SessionRouter>,
    session: Option<Arc<BridgeSession>>,
    writer_id: Option<u64>,
    disarmed: bool,
}

impl EarlyDisconnectGuard {
    fn new(
        router: Arc<SessionRouter>,
        session: Option<Arc<BridgeSession>>,
        writer_id: Option<u64>,
    ) -> Self {
        Self {
            router,
            session,
            writer_id,
            disarmed: false,
        }
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for EarlyDisconnectGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        if let (Some(sess), Some(wid)) = (self.session.take(), self.writer_id) {
            self.router
                .on_client_disconnect(&sess, wid, "Client disconnected");
        }
    }
}

struct ResumingAcpGuard {
    router: Arc<SessionRouter>,
    acp_id: String,
}

impl Drop for ResumingAcpGuard {
    fn drop(&mut self) {
        self.router
            .state
            .lock()
            .unwrap()
            .resuming_acp_ids
            .remove(&self.acp_id);
    }
}

struct SwitchCancelGuard {
    router: Arc<SessionRouter>,
    session: Arc<BridgeSession>,
    disarmed: bool,
}

impl Drop for SwitchCancelGuard {
    fn drop(&mut self) {
        if !self.disarmed {
            // Do NOT restore to Idle with a potentially desynced model — tear down so next turn cleanly resumes.
            self.router
                .destroy_session(&self.session, "Client disconnected during model switch", false);
        }
    }
}

struct CreateCancelGuard {
    aborted: Arc<AtomicBool>,
    broker: Arc<ToolBroker>,
    bridge_id: String,
    has_mcp: bool,
    disarmed: bool,
}

impl Drop for CreateCancelGuard {
    fn drop(&mut self) {
        if !self.disarmed {
            self.aborted.store(true, Ordering::Release);
            if self.has_mcp {
                self.broker
                    .unregister_session(&self.bridge_id, "Client disconnected");
            }
        }
    }
}

/// Returns `false` if `writer` was already finished so caller can re-buffer the update.
fn apply_update_to_writer(writer: &AnthropicResponseWriter, update: &Value) -> bool {
    if writer.is_finished() {
        return false;
    }
    let content = update.get("content");
    if content.and_then(|c| c.get("type")).and_then(Value::as_str) != Some("text") {
        return true;
    }
    let Some(text) = content.and_then(|c| c.get("text")).and_then(Value::as_str) else {
        return true;
    };
    if text.is_empty() {
        return true;
    }
    match update.get("sessionUpdate").and_then(Value::as_str) {
        Some("agent_thought_chunk") => writer.write_thinking(text),
        Some("agent_message_chunk") => writer.write_text(text),
        _ => true,
    }
}

fn map_stop_reason(raw: &str) -> &'static str {
    match raw {
        "max_tokens" => "max_tokens",
        "stop_sequence" => "stop_sequence",
        "refusal" => "refusal",
        _ => "end_turn",
    }
}

fn strip_model_suffix(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.ends_with(']') {
        if let Some(idx) = trimmed.rfind('[') {
            if idx + 2 <= trimmed.len() && !trimmed[idx + 1..trimmed.len() - 1].contains(']') {
                return trimmed[..idx].trim().to_string();
            }
        }
    }
    trimmed.to_string()
}

fn hash_mcp_tools(tools: &[Value]) -> String {
    let mcp: Vec<Value> = tools.iter().map(anthropic_tool_to_mcp).collect();
    hash_value(&Value::Array(mcp))
}

fn matches_session_core(s: &SessionInner, core: &CoreConfig) -> bool {
    if s.system_hash != core.system_hash
        || s.has_tools != core.has_tools
        || s.tool_choice_hash != core.tool_choice_hash
    {
        return false;
    }
    if !core.metadata_session_id.is_empty()
        && !s.metadata_session_id.is_empty()
        && s.metadata_session_id != core.metadata_session_id
    {
        return false;
    }
    true
}

fn extract_last_user_text(messages: &[Value]) -> String {
    let mut idx = messages.len();
    while idx > 0
        && messages[idx - 1].get("role").and_then(Value::as_str) == Some("system")
    {
        idx -= 1;
    }
    if idx == 0 {
        return String::new();
    }
    let last = &messages[idx - 1];
    if last.get("role").and_then(Value::as_str) != Some("user") {
        return String::new();
    }
    match last.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn system_contains_any(system: Option<&Value>, needles: &[&str]) -> bool {
    let Some(sys) = system else {
        return false;
    };
    if let Some(s) = sys.as_str() {
        return needles.iter().any(|n| s.contains(n));
    }
    if let Some(arr) = sys.as_array() {
        for b in arr {
            if b.get("type").and_then(Value::as_str) == Some("text") {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    if needles.iter().any(|n| t.contains(n)) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn is_progress_summary_prompt(messages: &[Value]) -> bool {
    let txt = extract_last_user_text(messages);
    !txt.is_empty()
        && txt.contains("Describe your most recent action in 3-5 words using present tense (-ing)")
        && txt.contains("Do not use tools.")
}

fn classify_side_query(
    body: &Value,
    messages: &[Value],
    tool_choice: Option<&Value>,
    thinking_enabled: bool,
) -> SideQueryProfile {
    if is_progress_summary_prompt(messages) {
        return SideQueryProfile {
            ephemeral: true,
            suppress_tools: true,
            strip_system: true,
            max_prompt_bytes: Some(24_000),
        };
    }

    // Claude Code's one-shot toolless internal prompts (away/status classifier, session title namer)
    // run with streaming + thinking enabled and high max_tokens; isolate them as ephemeral so they
    // never evict active coding sessions from the warm pool or pollute SessionStore.
    let has_no_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .map(|a| a.is_empty())
        .unwrap_or(true);
    if has_no_tools
        && messages.len() <= 2
        && system_contains_any(
            body.get("system"),
            &[
                "A user kicked off a Claude Code agent to do a coding task and walked away.",
                "You are naming a coding session so the user can pick it out of a long list of sessions.",
            ],
        )
    {
        return SideQueryProfile {
            ephemeral: true,
            suppress_tools: true,
            strip_system: false,
            max_prompt_bytes: None,
        };
    }

    let max_tokens = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(0);
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    if max_tokens > 0 && max_tokens <= 1024 {
        return SideQueryProfile {
            ephemeral: true,
            suppress_tools: false,
            strip_system: false,
            max_prompt_bytes: None,
        };
    }
    if tool_choice
        .and_then(|tc| tc.get("type"))
        .and_then(Value::as_str)
        == Some("none")
    {
        return SideQueryProfile {
            ephemeral: true,
            suppress_tools: true,
            strip_system: false,
            max_prompt_bytes: None,
        };
    }
    if !thinking_enabled && !stream {
        return SideQueryProfile {
            ephemeral: true,
            suppress_tools: false,
            strip_system: false,
            max_prompt_bytes: None,
        };
    }
    if !thinking_enabled && max_tokens > 0 && max_tokens <= 4096 {
        return SideQueryProfile {
            ephemeral: true,
            suppress_tools: false,
            strip_system: false,
            max_prompt_bytes: None,
        };
    }
    if !stream && max_tokens > 0 && max_tokens <= 2048 {
        return SideQueryProfile {
            ephemeral: true,
            suppress_tools: false,
            strip_system: false,
            max_prompt_bytes: None,
        };
    }
    SideQueryProfile {
        ephemeral: false,
        suppress_tools: false,
        strip_system: false,
        max_prompt_bytes: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_summary_still_detected_with_trailing_system_message() {
        let messages = vec![
            json!({ "role": "assistant", "content": [{ "type": "tool_use", "id": "t1", "name": "Read", "input": {} }] }),
            json!({
                "role": "user",
                "content": [
                    { "type": "tool_result", "tool_use_id": "t1", "content": "ok" },
                    { "type": "text", "text": "Describe your most recent action in 3-5 words using present tense (-ing). Do not use tools." }
                ]
            }),
            json!({ "role": "system", "content": "The task tools haven't been used recently." }),
        ];
        let body = json!({ "stream": true, "max_tokens": 32000, "tools": [{ "name": "Read" }] });
        let profile = classify_side_query(&body, &messages, None, true);
        assert!(profile.ephemeral);
        assert!(profile.suppress_tools);
        assert!(profile.strip_system);
        assert_eq!(profile.max_prompt_bytes, Some(24_000));
    }

    #[test]
    fn streaming_toolless_claude_code_classifiers_are_ephemeral() {
        let msgs = vec![json!({ "role": "user", "content": "Current state: working" })];
        let status_body = json!({
            "stream": true,
            "max_tokens": 4096,
            "system": [{ "type": "text", "text": "A user kicked off a Claude Code agent to do a coding task and walked away. Read the tail..." }]
        });
        let p1 = classify_side_query(&status_body, &msgs, None, true);
        assert!(p1.ephemeral);
        assert!(p1.suppress_tools);
        assert!(!p1.strip_system);

        let title_body = json!({
            "stream": true,
            "max_tokens": 4096,
            "system": "You are Claude Code.\n\nYou are naming a coding session so the user can pick it out of a long list of sessions."
        });
        let p2 = classify_side_query(&title_body, &msgs, None, true);
        assert!(p2.ephemeral);
        assert!(p2.suppress_tools);
        assert!(!p2.strip_system);

        // Plain toolless user chat must NOT be marked ephemeral.
        let plain_body = json!({
            "stream": true,
            "max_tokens": 4096,
            "system": "You are a helpful assistant."
        });
        let p3 = classify_side_query(&plain_body, &msgs, None, true);
        assert!(!p3.ephemeral);
    }
}
