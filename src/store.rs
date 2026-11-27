//! Disk-backed session persistence index mapping conversation fingerprints -> live `agy acp` sessionId.
//! Supports both exact prefix lookup and microcompaction-resilient tail-anchor lookup across
//! bridge restarts, Mac reboots, idle eviction, and `claude --resume`, with serialized debounced atomic flushes.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::Notify;

use crate::anthropic::ConversationFingerprint;
use crate::config::{ensure_private_dir, now_ms, random_hex, write_private_file_excl};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchType {
    Exact,
    Tail,
}

#[derive(Debug, Clone)]
pub struct CoreConfig {
    pub system_hash: String,
    pub has_tools: bool,
    pub tool_choice_hash: String,
    pub metadata_session_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedSessionRecord {
    pub acp_session_id: String,
    #[serde(default)]
    pub mcp_name: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub system_hash: String,
    #[serde(default)]
    pub has_tools: bool,
    #[serde(default)]
    pub tool_choice_hash: String,
    #[serde(default)]
    pub tools_hash: String,
    #[serde(default)]
    pub metadata_session_id: String,
    #[serde(default)]
    pub root_anchor_hash: String,
    #[serde(default)]
    pub tail_anchor_hash: String,
    #[serde(default)]
    pub msg_count: usize,
    #[serde(default)]
    pub updated_at: u64,
    #[serde(default)]
    pub last_acp_used_tokens: u64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StoreFile {
    version: u32,
    by_prefix_hash: HashMap<String, PersistedSessionRecord>,
}

struct StoreInner {
    by_prefix_hash: HashMap<String, PersistedSessionRecord>,
    prefix_by_acp_id: HashMap<String, String>,
    dirty: bool,
}

pub struct SessionStore {
    file_path: Option<PathBuf>,
    max_entries: usize,
    ttl_ms: u64,
    flush_debounce_ms: u64,
    inner: Arc<Mutex<StoreInner>>,
    /// Serializes snapshot capture + atomic disk rename across async flusher and shutdown flush.
    /// Lock order: ALWAYS `write_lock` -> `inner` (never `inner` -> `write_lock`).
    write_lock: Arc<Mutex<()>>,
    flush_notify: Notify,
    stopping: AtomicBool,
}

impl SessionStore {
    pub fn new(
        file_path: Option<PathBuf>,
        max_entries: usize,
        ttl_ms: u64,
        flush_debounce_ms: u64,
    ) -> Arc<Self> {
        let store = Arc::new(Self {
            file_path,
            max_entries,
            ttl_ms,
            flush_debounce_ms,
            inner: Arc::new(Mutex::new(StoreInner {
                by_prefix_hash: HashMap::new(),
                prefix_by_acp_id: HashMap::new(),
                dirty: false,
            })),
            write_lock: Arc::new(Mutex::new(())),
            flush_notify: Notify::new(),
            stopping: AtomicBool::new(false),
        });
        store.load();
        store
    }

    pub fn spawn_flusher(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let store = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                store.flush_notify.notified().await;
                if store.stopping.load(Ordering::Acquire) {
                    store.flush_once_async().await;
                    break;
                }
                if store.flush_debounce_ms > 0 {
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_millis(store.flush_debounce_ms)) => {}
                        _ = store.flush_notify.notified(), if store.stopping.load(Ordering::Acquire) => {}
                    }
                }
                store.flush_once_async().await;
                if store.stopping.load(Ordering::Acquire) {
                    break;
                }
            }
        })
    }

    /// Gracefully stop the background flusher (awaiting any in-flight `spawn_blocking` write)
    /// and perform one final synchronous flush under `write_lock`.
    pub async fn shutdown(&self, handle: Option<tokio::task::JoinHandle<()>>) {
        self.stopping.store(true, Ordering::Release);
        self.flush_notify.notify_waiters();
        if let Some(h) = handle {
            let _ = h.await;
        }
        self.flush_sync();
    }

    pub fn size(&self) -> usize {
        self.inner.lock().unwrap().by_prefix_hash.len()
    }

    pub fn find(
        &self,
        fp: &ConversationFingerprint,
        config: &CoreConfig,
    ) -> Option<(PersistedSessionRecord, MatchType)> {
        if self.file_path.is_none() {
            return None;
        }
        let now = now_ms();
        let mut inner = self.inner.lock().unwrap();
        let mut mutated = false;

        // Tier 1: exact full-prefix match.
        if !fp.exact_prefix_hash.is_empty() {
            if let Some(entry) = inner.by_prefix_hash.get(&fp.exact_prefix_hash).cloned() {
                if now.saturating_sub(entry.updated_at) > self.ttl_ms {
                    Self::remove_prefix_locked(&mut inner, &fp.exact_prefix_hash);
                    mutated = true;
                } else if matches_core_config(&entry, config) {
                    return Some((entry, MatchType::Exact));
                }
            }
        }

        // Tier 2: microcompaction-resilient anchor match (same msg_count + root + last 4 turns).
        let mut expired_keys = Vec::new();
        let mut best_tail: Option<PersistedSessionRecord> = None;
        if fp.msg_count > 0 && !fp.root_anchor_hash.is_empty() && !fp.tail_anchor_hash.is_empty() {
            for (k, entry) in &inner.by_prefix_hash {
                if now.saturating_sub(entry.updated_at) > self.ttl_ms {
                    expired_keys.push(k.clone());
                    continue;
                }
                if !matches_core_config(entry, config) {
                    continue;
                }
                if entry.msg_count == fp.msg_count
                    && entry.root_anchor_hash == fp.root_anchor_hash
                    && entry.tail_anchor_hash == fp.tail_anchor_hash
                {
                    let replace = match &best_tail {
                        None => true,
                        Some(prev) => entry.updated_at > prev.updated_at,
                    };
                    if replace {
                        best_tail = Some(entry.clone());
                    }
                }
            }
        }

        for k in expired_keys {
            Self::remove_prefix_locked(&mut inner, &k);
            mutated = true;
        }

        if mutated {
            inner.dirty = true;
            drop(inner);
            self.flush_notify.notify_one();
        }
        best_tail.map(|e| (e, MatchType::Tail))
    }

    pub fn save(&self, fp: &ConversationFingerprint, mut record: PersistedSessionRecord) {
        if self.file_path.is_none()
            || fp.exact_prefix_hash.is_empty()
            || record.acp_session_id.is_empty()
        {
            return;
        }
        record.root_anchor_hash = fp.root_anchor_hash.clone();
        record.tail_anchor_hash = fp.tail_anchor_hash.clone();
        record.msg_count = fp.msg_count;
        record.updated_at = now_ms();

        {
            let mut inner = self.inner.lock().unwrap();
            // Enforce 1-to-1 invariant: each live ACP session maps to its latest completed prefix.
            if let Some(prev_prefix) = inner.prefix_by_acp_id.get(&record.acp_session_id).cloned() {
                if prev_prefix != fp.exact_prefix_hash {
                    inner.by_prefix_hash.remove(&prev_prefix);
                }
            }
            if let Some(prev_entry) = inner.by_prefix_hash.get(&fp.exact_prefix_hash).cloned() {
                if prev_entry.acp_session_id != record.acp_session_id {
                    inner.prefix_by_acp_id.remove(&prev_entry.acp_session_id);
                }
            }
            inner
                .prefix_by_acp_id
                .insert(record.acp_session_id.clone(), fp.exact_prefix_hash.clone());
            inner
                .by_prefix_hash
                .insert(fp.exact_prefix_hash.clone(), record);
            self.prune_locked(&mut inner);
            inner.dirty = true;
        }
        self.flush_notify.notify_one();
    }

    pub fn delete_by_prefix_hash(&self, prefix_hash: &str) {
        if self.file_path.is_none() || prefix_hash.is_empty() {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        if Self::remove_prefix_locked(&mut inner, prefix_hash) {
            inner.dirty = true;
            drop(inner);
            self.flush_notify.notify_one();
        }
    }

    pub fn invalidate_by_acp_id(&self, acp_session_id: &str) {
        if self.file_path.is_none() || acp_session_id.is_empty() {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        if let Some(prefix) = inner.prefix_by_acp_id.remove(acp_session_id) {
            inner.by_prefix_hash.remove(&prefix);
            inner.dirty = true;
            drop(inner);
            self.flush_notify.notify_one();
        }
    }

    pub fn flush_sync(&self) {
        let Some(ref path) = self.file_path else {
            return;
        };
        flush_serialized(path, &self.write_lock, &self.inner);
    }

    async fn flush_once_async(&self) {
        let Some(ref path) = self.file_path else {
            return;
        };
        let path_owned = path.clone();
        let write_lock = Arc::clone(&self.write_lock);
        let inner = Arc::clone(&self.inner);
        let res = tokio::task::spawn_blocking(move || {
            flush_serialized(&path_owned, &write_lock, &inner);
        })
        .await;
        if let Err(err) = res {
            eprintln!("[session-store] persist task panicked: {err}");
        }
    }

    fn load(&self) {
        let Some(ref path) = self.file_path else {
            return;
        };
        let raw = match fs::read_to_string(path) {
            Ok(s) if !s.trim().is_empty() => s,
            _ => return,
        };
        let parsed: Value = match serde_json::from_str(&raw) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("[session-store] failed to load {}: {err}", path.display());
                return;
            }
        };
        let Some(by_prefix_obj) = parsed.get("byPrefixHash").and_then(Value::as_object) else {
            return;
        };

        let now = now_ms();
        let mut entries: Vec<(String, PersistedSessionRecord)> = Vec::new();
        for (prefix_hash, val) in by_prefix_obj {
            if let Some(rec) = parse_persisted_record(val) {
                entries.push((prefix_hash.clone(), rec));
            }
        }
        entries.sort_by_key(|(_, v)| v.updated_at);

        let mut inner = self.inner.lock().unwrap();
        for (prefix_hash, entry) in entries {
            if now.saturating_sub(entry.updated_at) > self.ttl_ms {
                continue;
            }
            if let Some(prev) = inner.prefix_by_acp_id.get(&entry.acp_session_id).cloned() {
                inner.by_prefix_hash.remove(&prev);
            }
            inner
                .prefix_by_acp_id
                .insert(entry.acp_session_id.clone(), prefix_hash.clone());
            inner.by_prefix_hash.insert(prefix_hash, entry);
        }
        self.prune_locked(&mut inner);
    }

    fn remove_prefix_locked(inner: &mut StoreInner, prefix_hash: &str) -> bool {
        if let Some(existing) = inner.by_prefix_hash.remove(prefix_hash) {
            if inner
                .prefix_by_acp_id
                .get(&existing.acp_session_id)
                .map(String::as_str)
                == Some(prefix_hash)
            {
                inner.prefix_by_acp_id.remove(&existing.acp_session_id);
            }
            true
        } else {
            false
        }
    }

    fn prune_locked(&self, inner: &mut StoreInner) {
        let now = now_ms();
        let expired: Vec<String> = inner
            .by_prefix_hash
            .iter()
            .filter(|(_, v)| now.saturating_sub(v.updated_at) > self.ttl_ms)
            .map(|(k, _)| k.clone())
            .collect();
        for k in expired {
            Self::remove_prefix_locked(inner, &k);
        }

        if inner.by_prefix_hash.len() <= self.max_entries {
            return;
        }
        let mut by_age: Vec<(String, u64)> = inner
            .by_prefix_hash
            .iter()
            .map(|(k, v)| (k.clone(), v.updated_at))
            .collect();
        by_age.sort_by_key(|(_, ts)| *ts);
        let excess = inner.by_prefix_hash.len().saturating_sub(self.max_entries);
        for (k, _) in by_age.into_iter().take(excess) {
            Self::remove_prefix_locked(inner, &k);
        }
    }
}

/// Capture snapshot and write atomically while holding `write_lock` so two writers can never
/// rename stale snapshots out of order. Restores `dirty = true` and cleans up temp file on error.
fn flush_serialized(path: &PathBuf, write_lock: &Mutex<()>, inner: &Mutex<StoreInner>) {
    let _write_guard = write_lock.lock().unwrap();
    loop {
        let snapshot = {
            let mut g = inner.lock().unwrap();
            if !g.dirty {
                return;
            }
            g.dirty = false;
            StoreFile {
                version: 2,
                by_prefix_hash: g.by_prefix_hash.clone(),
            }
        };
        if let Err(err) = write_store_atomic(path, &snapshot) {
            eprintln!("[session-store] failed to persist {}: {err}", path.display());
            inner.lock().unwrap().dirty = true;
            return;
        }
        if !inner.lock().unwrap().dirty {
            return;
        }
    }
}

fn parse_persisted_record(val: &Value) -> Option<PersistedSessionRecord> {
    let obj = val.as_object()?;
    let acp_session_id = obj
        .get("acpSessionId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?
        .to_string();
    let str_field = |k: &str| -> String {
        obj.get(k)
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or_default()
    };
    Some(PersistedSessionRecord {
        acp_session_id,
        mcp_name: str_field("mcpName"),
        model: str_field("model"),
        system_hash: str_field("systemHash"),
        has_tools: obj.get("hasTools").and_then(Value::as_bool).unwrap_or(false),
        tool_choice_hash: str_field("toolChoiceHash"),
        tools_hash: str_field("toolsHash"),
        metadata_session_id: str_field("metadataSessionId"),
        root_anchor_hash: str_field("rootAnchorHash"),
        tail_anchor_hash: str_field("tailAnchorHash"),
        msg_count: obj.get("msgCount").and_then(Value::as_u64).unwrap_or(0) as usize,
        updated_at: obj.get("updatedAt").and_then(Value::as_u64).unwrap_or(0),
        last_acp_used_tokens: obj
            .get("lastAcpUsedTokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    })
}

fn matches_core_config(entry: &PersistedSessionRecord, config: &CoreConfig) -> bool {
    if entry.system_hash != config.system_hash
        || entry.has_tools != config.has_tools
        || entry.tool_choice_hash != config.tool_choice_hash
    {
        return false;
    }
    if !config.metadata_session_id.is_empty()
        && !entry.metadata_session_id.is_empty()
        && entry.metadata_session_id != config.metadata_session_id
    {
        return false;
    }
    true
}

fn write_store_atomic(path: &PathBuf, store: &StoreFile) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        ensure_private_dir(dir)?;
    }
    let payload = serde_json::to_vec(store)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let tmp_name = format!(
        "{}.tmp.{}.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("sessions.json"),
        std::process::id(),
        random_hex(4)
    );
    let tmp_path = path.with_file_name(tmp_name);
    if let Err(err) = write_private_file_excl(&tmp_path, &payload) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cfg() -> CoreConfig {
        CoreConfig {
            system_hash: "sys1".into(),
            has_tools: true,
            tool_choice_hash: "tc1".into(),
            metadata_session_id: "sess-a".into(),
        }
    }

    fn sample_rec(acp_id: &str) -> PersistedSessionRecord {
        PersistedSessionRecord {
            acp_session_id: acp_id.into(),
            mcp_name: "cc_12345678".into(),
            model: "gemini-4-neon-xhigh".into(),
            system_hash: "sys1".into(),
            has_tools: true,
            tool_choice_hash: "tc1".into(),
            tools_hash: "th1".into(),
            metadata_session_id: "sess-a".into(),
            root_anchor_hash: String::new(),
            tail_anchor_hash: String::new(),
            msg_count: 0,
            updated_at: 0,
            last_acp_used_tokens: 1234,
        }
    }

    #[test]
    fn exact_and_tail_match_and_reload() {
        let dir = std::env::temp_dir().join(format!("agy-store-test-dir-{}", random_hex(6)));
        let tmp = dir.join("sessions.json");
        let store = SessionStore::new(Some(tmp.clone()), 50, 60_000, 10);
        let fp1 = ConversationFingerprint {
            exact_prefix_hash: "exact_old".into(),
            root_anchor_hash: "root_a".into(),
            tail_anchor_hash: "tail_a".into(),
            msg_count: 8,
        };
        store.save(&fp1, sample_rec("acp-1"));
        assert_eq!(store.size(), 1);
        store.flush_sync();

        let reloaded = SessionStore::new(Some(tmp.clone()), 50, 60_000, 10);
        assert_eq!(reloaded.size(), 1);

        // Exact hit
        let (rec, mt) = reloaded.find(&fp1, &sample_cfg()).unwrap();
        assert_eq!(rec.acp_session_id, "acp-1");
        assert_eq!(mt, MatchType::Exact);

        // Microcompacted prefix -> Tier 2 tail hit
        let fp_mutated = ConversationFingerprint {
            exact_prefix_hash: "exact_different".into(),
            root_anchor_hash: "root_a".into(),
            tail_anchor_hash: "tail_a".into(),
            msg_count: 8,
        };
        let (rec2, mt2) = reloaded.find(&fp_mutated, &sample_cfg()).unwrap();
        assert_eq!(rec2.acp_session_id, "acp-1");
        assert_eq!(mt2, MatchType::Tail);

        // Saving a newer prefix for same acp_session_id drops the old prefix (1-to-1 invariant)
        let fp2 = ConversationFingerprint {
            exact_prefix_hash: "exact_new".into(),
            root_anchor_hash: "root_a".into(),
            tail_anchor_hash: "tail_b".into(),
            msg_count: 10,
        };
        reloaded.save(&fp2, sample_rec("acp-1"));
        assert_eq!(reloaded.size(), 1);
        assert!(reloaded.find(&fp1, &sample_cfg()).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tolerant_load_skips_bad_entries_and_handles_null_fields() {
        let dir = std::env::temp_dir().join(format!("agy-store-tolerant-{}", random_hex(6)));
        ensure_private_dir(&dir).unwrap();
        let tmp = dir.join("sessions.json");
        let now = now_ms();
        let raw = format!(
            r#"{{
                "version": 2,
                "byPrefixHash": {{
                    "bad_missing_id": {{ "model": "x", "updatedAt": {now} }},
                    "bad_null": null,
                    "good_with_nulls": {{
                        "acpSessionId": "acp-good",
                        "mcpName": null,
                        "lastAcpUsedTokens": null,
                        "systemHash": "sys1",
                        "hasTools": true,
                        "toolChoiceHash": "tc1",
                        "updatedAt": {now}
                    }}
                }}
            }}"#
        );
        fs::write(&tmp, raw).unwrap();
        let store = SessionStore::new(Some(tmp.clone()), 50, 60_000, 10);
        assert_eq!(store.size(), 1);
        let fp = ConversationFingerprint {
            exact_prefix_hash: "good_with_nulls".into(),
            root_anchor_hash: String::new(),
            tail_anchor_hash: String::new(),
            msg_count: 0,
        };
        let (rec, _) = store.find(&fp, &sample_cfg()).unwrap();
        assert_eq!(rec.acp_session_id, "acp-good");
        let _ = fs::remove_dir_all(&dir);
    }
}
