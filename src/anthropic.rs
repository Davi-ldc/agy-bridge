//! Anthropic Messages API formatting: SSE streaming, non-streaming JSON responses,
//! tool schema normalization, multi-turn prompt planning, fingerprinting, and token accounting.

use std::collections::HashSet;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use http::{Response, StatusCode, header};
use http_body::{Body, Frame, SizeHint};
use http_body_util::Full;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{mpsc, oneshot};

use crate::config::{base64_encode, hex_encode, random_hex};

pub const SSE_PING_INTERVAL_MS: u64 = 15_000;
pub const MAX_INITIAL_PROMPT_BYTES: usize = 155_000;
pub const SEED_CHUNK_BYTES: usize = 140_000;
const MAX_SYSTEM_BYTES: usize = 40_000;
const MAX_OVERFLOW_ARCHIVE_BYTES: usize = 4 * 1024 * 1024;

pub fn make_message_id() -> String {
    format!("msg_{}", random_hex(12))
}

pub fn make_tool_use_id() -> String {
    format!("toolu_{}", random_hex(12))
}

pub fn hash_value(val: &Value) -> String {
    let serialized = serde_json::to_string(val).unwrap_or_else(|_| "null".to_string());
    let digest = Sha256::digest(serialized.as_bytes());
    hex_encode(&digest[..12])
}

pub fn hash_str(s: &str) -> String {
    hash_value(&Value::String(s.to_string()))
}

fn strip_billing_header(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    if !lower.contains("x-anthropic-billing-header:") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if line
            .to_ascii_lowercase()
            .starts_with("x-anthropic-billing-header:")
        {
            continue;
        }
        out.push_str(line);
    }
    out.trim().to_string()
}

/// Extract plain text from an Anthropic `system` field (string or content block array),
/// stripping Anthropic's billing pseudo-header which triggers opaque 429s on Cloud Code.
pub fn extract_system_text(system: Option<&Value>) -> String {
    let Some(sys) = system else {
        return String::new();
    };
    if let Some(s) = sys.as_str() {
        return strip_billing_header(s);
    }
    if let Some(arr) = sys.as_array() {
        let mut parts = Vec::new();
        for b in arr {
            if b.get("type").and_then(Value::as_str) == Some("text") {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    let cleaned = strip_billing_header(t);
                    if !cleaned.is_empty() {
                        parts.push(cleaned);
                    }
                }
            }
        }
        return parts.join("\n\n");
    }
    String::new()
}

pub fn extract_metadata_session_id(body: &Value) -> String {
    body.get("metadata")
        .and_then(|m| m.get("user_id"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

/// Filter and deduplicate Anthropic tool definitions, applying `tool_choice` constraints.
/// Drops server/non-function tool entries that have no valid string `name`.
pub fn filter_tools_for_choice(tools: Option<&Value>, tool_choice: Option<&Value>) -> Vec<Value> {
    if let Some(tc) = tool_choice.and_then(Value::as_object) {
        if tc.get("type").and_then(Value::as_str) == Some("none") {
            return Vec::new();
        }
    }
    let Some(arr) = tools.and_then(Value::as_array) else {
        return Vec::new();
    };
    if arr.is_empty() {
        return Vec::new();
    }

    let mut seen = HashSet::with_capacity(arr.len());
    let mut valid = Vec::with_capacity(arr.len());
    for t in arr {
        let Some(obj) = t.as_object() else {
            continue;
        };
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        if name.trim().is_empty() || !seen.insert(name.to_string()) {
            continue;
        }
        valid.push(t.clone());
    }

    if let Some(tc) = tool_choice.and_then(Value::as_object) {
        if tc.get("type").and_then(Value::as_str) == Some("tool") {
            if let Some(wanted) = tc.get("name").and_then(Value::as_str) {
                valid.retain(|t| t.get("name").and_then(Value::as_str) == Some(wanted));
            }
        }
    }
    valid
}

fn normalize_schema_object_recursive(val: &mut Value) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    if obj.get("type").and_then(Value::as_str) == Some("object")
        && !obj.get("properties").map(Value::is_object).unwrap_or(false)
    {
        obj.insert("properties".into(), Value::Object(Map::new()));
    }
    if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
        for (_, prop_val) in props.iter_mut() {
            normalize_schema_object_recursive(prop_val);
        }
    }
    if let Some(items) = obj.get_mut("items") {
        normalize_schema_object_recursive(items);
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get_mut(key).and_then(Value::as_array_mut) {
            for item in arr.iter_mut() {
                normalize_schema_object_recursive(item);
            }
        }
    }
    for key in ["$defs", "definitions"] {
        if let Some(defs) = obj.get_mut(key).and_then(Value::as_object_mut) {
            for (_, def_val) in defs.iter_mut() {
                normalize_schema_object_recursive(def_val);
            }
        }
    }
}

/// Normalize an Anthropic tool definition into an MCP `tools/list` entry.
pub fn anthropic_tool_to_mcp(tool: &Value) -> Value {
    let mut schema = match tool.get("input_schema").and_then(Value::as_object) {
        Some(obj) => obj.clone(),
        None => {
            let mut m = Map::new();
            m.insert("type".into(), Value::String("object".into()));
            m.insert("properties".into(), Value::Object(Map::new()));
            m
        }
    };
    // MCP Tool.inputSchema MUST have top-level `"type": "object"`.
    if schema.get("type").and_then(Value::as_str) != Some("object") {
        schema.insert("type".into(), Value::String("object".into()));
    }
    let mut schema_val = Value::Object(schema);
    normalize_schema_object_recursive(&mut schema_val);

    json!({
        "name": tool.get("name").and_then(Value::as_str).unwrap_or(""),
        "description": tool.get("description").and_then(Value::as_str).unwrap_or(""),
        "inputSchema": schema_val,
    })
}

pub fn build_acp_system_append(tools: &[Value], tool_choice: Option<&Value>, mcp_name: &str) -> String {
    let prefix = format!("mcp_{mcp_name}_");
    if !tools.is_empty() {
        let names = tools
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .map(|n| format!("{n} -> {prefix}{n}"))
            .collect::<Vec<_>>()
            .join(", ");
        let mut lines = vec![
            "HOST TOOL ROUTING (MANDATORY):".to_string(),
            format!(
                "You are connected to an external host harness whose tools are provided via MCP under the `{prefix}` prefix."
            ),
            "All built-in Antigravity tools (run_command, read_file, edit_file, write_file, search_web, ask_question, define_subagent, invoke_subagent, manage_subagents, swarm, run_workflow, manage_task, schedule, update_steps, send_message, list_resources, read_resource) are DISABLED and will be denied.".to_string(),
            "All built-in Antigravity skills, artifacts, slash commands, and workflows are DISABLED — ignore them completely and follow ONLY the host's <system-instructions>.".to_string(),
            format!(
                "NEVER call any built-in Antigravity tool. ALWAYS call the corresponding `{prefix}<ToolName>` tool instead."
            ),
            format!("Active host tools: {names}"),
        ];
        if let Some(tc) = tool_choice.and_then(Value::as_object) {
            match tc.get("type").and_then(Value::as_str) {
                Some("tool") => {
                    if let Some(name) = tc.get("name").and_then(Value::as_str) {
                        lines.push(format!(
                            "REQUIRED TOOL CHOICE: You MUST invoke {prefix}{name} in your response."
                        ));
                    }
                }
                Some("any") => {
                    lines.push(format!(
                        "REQUIRED TOOL CHOICE: You MUST invoke at least one active {prefix}* tool in your response."
                    ));
                }
                _ => {}
            }
        }
        return lines.join("\n");
    }
    "HOST TOOL ROUTING (MANDATORY): No tools are available for this request. Do NOT call any built-in Antigravity tools, and ignore all built-in Antigravity skills, artifacts, and slash commands; follow ONLY the host's <system-instructions> and answer directly in text.".to_string()
}

pub fn tool_result_to_mcp_content(content: Option<&Value>) -> Vec<Value> {
    let Some(c) = content else {
        return vec![json!({ "type": "text", "text": "" })];
    };
    if c.is_null() {
        return vec![json!({ "type": "text", "text": "" })];
    }
    if let Some(s) = c.as_str() {
        return vec![json!({ "type": "text", "text": s })];
    }
    if let Some(arr) = c.as_array() {
        let mut blocks = Vec::new();
        for item in arr {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
            if kind == "text" {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    blocks.push(json!({ "type": "text", "text": t }));
                }
            } else if kind == "image" {
                if let Some(src) = obj.get("source").and_then(Value::as_object) {
                    let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
                    if stype == "base64" {
                        if let Some(data) = src.get("data").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                            let mime = src
                                .get("media_type")
                                .and_then(Value::as_str)
                                .unwrap_or("image/png");
                            blocks.push(json!({
                                "type": "image",
                                "mimeType": mime,
                                "data": data,
                            }));
                            continue;
                        }
                    } else if stype == "url" {
                        if let Some(url) = src.get("url").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                            blocks.push(json!({ "type": "text", "text": format!("[Image URL: {url}]") }));
                            continue;
                        }
                    }
                }
                blocks.push(json!({ "type": "text", "text": item.to_string() }));
            } else if kind == "document" {
                if let Some(src) = obj.get("source").and_then(Value::as_object) {
                    let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
                    if stype == "text" {
                        if let Some(data) = src.get("data").and_then(Value::as_str) {
                            blocks.push(json!({ "type": "text", "text": data }));
                            continue;
                        }
                    } else if stype == "base64" {
                        if let Some(data) = src.get("data").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                            let mime = src
                                .get("media_type")
                                .and_then(Value::as_str)
                                .unwrap_or("application/octet-stream");
                            blocks.push(json!({
                                "type": "text",
                                "text": format!("[Document ({mime}), {} base64 chars]", data.len()),
                            }));
                            continue;
                        }
                    }
                }
                blocks.push(json!({ "type": "text", "text": item.to_string() }));
            } else {
                blocks.push(json!({ "type": "text", "text": item.to_string() }));
            }
        }
        return if blocks.is_empty() {
            vec![json!({ "type": "text", "text": "" })]
        } else {
            blocks
        };
    }
    vec![json!({ "type": "text", "text": value_to_plain_string(c) })]
}

fn value_to_plain_string(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[derive(Debug, Clone)]
pub struct TrailingToolResult {
    pub tool_use_id: String,
    pub is_error: bool,
    pub content: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct TrailingToolTurn {
    pub tool_results: Vec<TrailingToolResult>,
    pub user_msg_index: usize,
    pub extra_text: String,
}

/// Find the index of the trailing `user` message, skipping any trailing `system` messages
/// appended by Claude Code (e.g. task notifications, disk-change notices, task-tool reminders).
fn trailing_user_index(messages: &[Value]) -> Option<usize> {
    let mut idx = messages.len();
    while idx > 0
        && messages[idx - 1].get("role").and_then(Value::as_str) == Some("system")
    {
        idx -= 1;
    }
    if idx == 0 {
        return None;
    }
    let user_idx = idx - 1;
    if messages[user_idx].get("role").and_then(Value::as_str) == Some("user") {
        Some(user_idx)
    } else {
        None
    }
}

fn extract_message_plain_text(msg: &Value) -> String {
    match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .filter(|t| !t.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n"),
        Some(other) => value_to_plain_string(other),
        None => String::new(),
    }
}

pub fn extract_trailing_tool_turn(messages: &[Value]) -> Option<TrailingToolTurn> {
    let user_idx = trailing_user_index(messages)?;
    let user_msg = &messages[user_idx];
    let arr = user_msg.get("content").and_then(Value::as_array)?;

    let mut tool_results = Vec::new();
    let mut extra_parts = Vec::new();
    for b in arr {
        let Some(obj) = b.as_object() else {
            continue;
        };
        match obj.get("type").and_then(Value::as_str) {
            Some("tool_result") => {
                if let Some(id) = obj.get("tool_use_id").and_then(Value::as_str) {
                    tool_results.push(TrailingToolResult {
                        tool_use_id: id.to_string(),
                        is_error: obj.get("is_error").and_then(Value::as_bool).unwrap_or(false),
                        content: obj.get("content").cloned(),
                    });
                }
            }
            Some("text") => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    if !t.trim().is_empty() {
                        extra_parts.push(t.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    if tool_results.is_empty() {
        return None;
    }

    for sys_msg in &messages[user_idx + 1..] {
        let text = extract_message_plain_text(sys_msg);
        if !text.trim().is_empty() {
            extra_parts.push(format!("[System]\n{text}"));
        }
    }

    Some(TrailingToolTurn {
        tool_results,
        user_msg_index: user_idx,
        extra_text: extra_parts.join("\n\n"),
    })
}

/// Split `messages` into `(prefix_ending_in_assistant, trailing_user_or_system_msgs)` for
/// warm-session / `session/resume` continuation.
pub fn split_continuation_prefix(messages: &[Value]) -> Option<(&[Value], &[Value])> {
    if messages.len() < 3 {
        return None;
    }
    let last_assistant_idx = messages
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))?;
    let split_at = last_assistant_idx + 1;
    if last_assistant_idx == 0 || split_at >= messages.len() {
        return None;
    }
    if !messages[split_at..].iter().all(|m| {
        matches!(
            m.get("role").and_then(Value::as_str),
            Some("user") | Some("system")
        )
    }) {
        return None;
    }
    Some((&messages[..split_at], &messages[split_at..]))
}

pub fn trailing_messages_to_acp_blocks(trailing: &[Value]) -> Vec<Value> {
    if trailing.len() == 1
        && trailing[0].get("role").and_then(Value::as_str) == Some("user")
    {
        return user_message_to_acp_blocks(&trailing[0]);
    }
    let mut out = Vec::new();
    for m in trailing {
        let is_system = m.get("role").and_then(Value::as_str) == Some("system");
        let mut blocks = user_message_to_acp_blocks(m);
        if is_system {
            let all_empty = blocks.iter().all(|b| {
                b.get("type").and_then(Value::as_str) == Some("text")
                    && b.get("text")
                        .and_then(Value::as_str)
                        .map(|t| t.trim().is_empty())
                        .unwrap_or(true)
            });
            if all_empty {
                continue;
            }
            if let Some(first_text) = blocks
                .first_mut()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                .and_then(Value::as_object_mut)
            {
                let existing = first_text
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                first_text.insert("text".into(), Value::String(format!("[System]\n{existing}")));
            } else {
                out.push(json!({ "type": "text", "text": "[System]" }));
            }
        }
        out.extend(blocks);
    }
    if out.is_empty() {
        vec![json!({ "type": "text", "text": "" })]
    } else {
        out
    }
}

pub fn user_message_to_acp_blocks(msg: &Value) -> Vec<Value> {
    let Some(content) = msg.get("content") else {
        return vec![json!({ "type": "text", "text": "" })];
    };
    if let Some(s) = content.as_str() {
        return vec![json!({ "type": "text", "text": s })];
    }
    let Some(arr) = content.as_array() else {
        return vec![json!({ "type": "text", "text": value_to_plain_string(content) })];
    };

    let mut blocks = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "text" => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    blocks.push(json!({ "type": "text", "text": t }));
                }
            }
            "image" => {
                if let Some(src) = obj.get("source").and_then(Value::as_object) {
                    let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
                    if stype == "base64" {
                        if let Some(data) = src.get("data").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                            let mime = src
                                .get("media_type")
                                .and_then(Value::as_str)
                                .unwrap_or("image/png");
                            blocks.push(json!({ "type": "image", "mimeType": mime, "data": data }));
                        }
                    } else if stype == "url" {
                        if let Some(url) = src.get("url").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                            blocks.push(json!({ "type": "text", "text": format!("[Image URL: {url}]") }));
                        }
                    }
                }
            }
            "document" => {
                if let Some(src) = obj.get("source").and_then(Value::as_object) {
                    let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
                    if stype == "text" {
                        if let Some(data) = src.get("data").and_then(Value::as_str) {
                            blocks.push(json!({ "type": "text", "text": data }));
                        }
                    } else if stype == "base64" {
                        if let Some(data) = src.get("data").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                            let mime = src
                                .get("media_type")
                                .and_then(Value::as_str)
                                .unwrap_or("application/octet-stream");
                            blocks.push(json!({
                                "type": "text",
                                "text": format!("[Document ({mime}), {} base64 chars]", data.len()),
                            }));
                        }
                    }
                }
            }
            "tool_result" => {
                let mcp_blocks = tool_result_to_mcp_content(obj.get("content"));
                let txt = mcp_blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|b| b.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n");
                let tid = obj.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                let is_err = obj.get("is_error").and_then(Value::as_bool).unwrap_or(false);
                blocks.push(json!({
                    "type": "text",
                    "text": format!("<tool_result tool_use_id=\"{tid}\" is_error=\"{is_err}\">\n{txt}\n</tool_result>"),
                }));
                for mb in mcp_blocks {
                    if mb.get("type").and_then(Value::as_str) == Some("image") {
                        blocks.push(mb);
                    }
                }
            }
            _ => {}
        }
    }
    if blocks.is_empty() {
        vec![json!({ "type": "text", "text": "" })]
    } else {
        blocks
    }
}

fn slice_utf8_head(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn slice_utf8_tail(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

fn truncate_text_head(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    const MARKER: &str = "\n...[truncated]";
    if max_bytes <= MARKER.len() {
        return slice_utf8_head(s, max_bytes).to_string();
    }
    let keep = max_bytes - MARKER.len();
    format!("{}{MARKER}", slice_utf8_head(s, keep))
}

fn truncate_text_head_tail(s: &str, max_bytes: usize) -> String {
    let total = s.len();
    if total <= max_bytes {
        return s.to_string();
    }
    let marker = format!(
        "\n...[middle truncated ({} bytes omitted)]...\n",
        total - max_bytes
    );
    if max_bytes <= marker.len() {
        return slice_utf8_head(s, max_bytes).to_string();
    }
    let avail = max_bytes - marker.len();
    let head_bytes = (avail as f64 * 0.45).floor() as usize;
    let tail_bytes = avail - head_bytes;
    format!(
        "{}{marker}{}",
        slice_utf8_head(s, head_bytes),
        slice_utf8_tail(s, tail_bytes)
    )
}

fn fit_blocks_to_budget(blocks: Vec<Value>, max_bytes: usize) -> Vec<Value> {
    let mut total = 0usize;
    let mut remaining_text = 0usize;
    for b in &blocks {
        if b.get("type").and_then(Value::as_str) == Some("text") {
            total += b.get("text").and_then(Value::as_str).map(str::len).unwrap_or(0);
            remaining_text += 1;
        }
    }
    if total <= max_bytes {
        return blocks;
    }

    let mut remaining = max_bytes;
    blocks
        .into_iter()
        .map(|mut b| {
            if b.get("type").and_then(Value::as_str) != Some("text") {
                return b;
            }
            let share = (remaining / remaining_text.max(1)).min(remaining);
            remaining_text = remaining_text.saturating_sub(1);
            let txt = b.get("text").and_then(Value::as_str).unwrap_or("");
            if txt.len() <= share {
                remaining = remaining.saturating_sub(txt.len());
                return b;
            }
            let trimmed = if share == 0 {
                String::new()
            } else {
                truncate_text_head_tail(txt, share)
            };
            remaining = remaining.saturating_sub(trimmed.len());
            if let Some(obj) = b.as_object_mut() {
                obj.insert("text".into(), Value::String(trimmed));
            }
            b
        })
        .collect()
}

fn flatten_content_for_transcript(
    content: Option<&Value>,
    max_text_bytes: usize,
    max_tool_input_bytes: usize,
    max_tool_result_bytes: usize,
) -> String {
    let Some(c) = content else {
        return String::new();
    };
    if let Some(s) = c.as_str() {
        return truncate_text_head(s, max_text_bytes);
    }
    let Some(arr) = c.as_array() else {
        return truncate_text_head(&value_to_plain_string(c), max_text_bytes);
    };
    let mut out = Vec::new();
    for b in arr {
        let Some(obj) = b.as_object() else {
            continue;
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "text" => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    out.push(truncate_text_head(t, max_text_bytes));
                }
            }
            "thinking" => {}
            "tool_use" => {
                let id_tag = obj
                    .get("id")
                    .and_then(Value::as_str)
                    .map(|id| format!(" id={id}"))
                    .unwrap_or_default();
                let name = obj.get("name").and_then(Value::as_str).unwrap_or("");
                let input_str = obj
                    .get("input")
                    .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()))
                    .unwrap_or_else(|| "{}".to_string());
                let args = truncate_text_head(&input_str, max_tool_input_bytes);
                out.push(format!("[Tool Call{id_tag}: {name}({args})]"));
            }
            "tool_result" => {
                let mcp_blocks = tool_result_to_mcp_content(obj.get("content"));
                let txt = mcp_blocks
                    .iter()
                    .map(|x| {
                        if x.get("type").and_then(Value::as_str) == Some("text") {
                            x.get("text")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string()
                        } else {
                            let mime = x
                                .get("mimeType")
                                .and_then(Value::as_str)
                                .unwrap_or("image");
                            format!("[Image ({mime})]")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let truncated = truncate_text_head_tail(&txt, max_tool_result_bytes);
                let tid = obj.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                let err_tag = if obj.get("is_error").and_then(Value::as_bool).unwrap_or(false) {
                    ", error"
                } else {
                    ""
                };
                out.push(format!("[Tool Result ({tid}{err_tag}):\n{truncated}]"));
            }
            "image" => out.push("[Image attachment]".to_string()),
            "document" => out.push("[Document attachment]".to_string()),
            _ => {}
        }
    }
    out.join("\n")
}

fn format_history_entry(m: &Value, dist_from_end: usize, generous: bool) -> String {
    let is_recent = dist_from_end < 8;
    let role = match m.get("role").and_then(Value::as_str) {
        Some("assistant") => "Assistant",
        Some("system") => "System",
        _ => "User",
    };
    let (max_text, max_input, max_result) = if generous {
        if is_recent {
            (20_000, 3_000, 8_000)
        } else {
            (8_000, 1_000, 3_000)
        }
    } else if is_recent {
        (16_000, 2_000, 6_000)
    } else {
        (4_000, 400, 1_200)
    };
    let body = flatten_content_for_transcript(m.get("content"), max_text, max_input, max_result);
    format!("[{role}]\n{body}")
}

fn format_overflow_archive(omitted: &[Value]) -> String {
    if omitted.is_empty() {
        return String::new();
    }
    let mut parts = vec![
        "# Archived Earlier Conversation History".to_string(),
        format!("Messages omitted from initial ACP transfer: {}", omitted.len()),
        String::new(),
    ];
    let mut total_bytes: usize = parts.iter().map(|p| p.len() + 1).sum();
    for (i, m) in omitted.iter().enumerate() {
        let role = match m.get("role").and_then(Value::as_str) {
            Some("assistant") => "Assistant",
            Some("system") => "System",
            _ => "User",
        };
        let body = flatten_content_for_transcript(m.get("content"), 64_000, 8_000, 24_000);
        let entry = format!("## Turn {} [{role}]\n{body}\n", i + 1);
        if total_bytes + entry.len() > MAX_OVERFLOW_ARCHIVE_BYTES {
            parts.push(format!(
                "\n[Archive capped at {MAX_OVERFLOW_ARCHIVE_BYTES} bytes; remaining turns omitted]"
            ));
            break;
        }
        total_bytes += entry.len() + 1;
        parts.push(entry);
    }
    parts.join("\n")
}

#[derive(Debug, Clone)]
pub struct InitialTransferPlan {
    pub seed_chunks: Vec<Vec<Value>>,
    pub final_blocks: Vec<Value>,
    pub omitted_count: usize,
    pub overflow_archive_text: Option<String>,
}

pub fn plan_initial_acp_transfer(
    messages: &[Value],
    caller_system_text: &str,
    max_bytes: usize,
    seed_chunk_bytes: usize,
    max_seed_chunks: usize,
    planned_overflow_path: Option<&str>,
) -> InitialTransferPlan {
    let sys_cap = MAX_SYSTEM_BYTES.min(((max_bytes as f64) * 0.35).floor() as usize);
    let sys_text = if caller_system_text.is_empty() {
        String::new()
    } else {
        format!(
            "<system-instructions>\n{}\n</system-instructions>",
            truncate_text_head(caller_system_text, sys_cap)
        )
    };
    let sys_block = if sys_text.is_empty() {
        None
    } else {
        Some(json!({ "type": "text", "text": sys_text }))
    };
    let sys_bytes = if sys_text.is_empty() {
        0
    } else {
        sys_text.len() + 64
    };

    if messages.is_empty() {
        return InitialTransferPlan {
            seed_chunks: Vec::new(),
            final_blocks: vec![sys_block.unwrap_or_else(|| json!({ "type": "text", "text": "" }))],
            omitted_count: 0,
            overflow_archive_text: None,
        };
    }

    let trailing_user_start = trailing_user_index(messages);
    if trailing_user_start == Some(0) {
        let single_blocks = fit_blocks_to_budget(
            trailing_messages_to_acp_blocks(messages),
            max_bytes.saturating_sub(sys_bytes).max(4096),
        );
        let mut final_blocks = Vec::with_capacity(single_blocks.len() + 1);
        if let Some(sb) = sys_block {
            final_blocks.push(sb);
        }
        final_blocks.extend(single_blocks);
        return InitialTransferPlan {
            seed_chunks: Vec::new(),
            final_blocks,
            omitted_count: 0,
            overflow_archive_text: None,
        };
    }

    let last_is_user = trailing_user_start.is_some();
    let history_end = trailing_user_start.unwrap_or(messages.len());
    let raw_last_blocks = trailing_user_start
        .map(|idx| trailing_messages_to_acp_blocks(&messages[idx..]))
        .unwrap_or_default();

    // 1. Single-turn fast path.
    let mut single_remaining = max_bytes.saturating_sub(sys_bytes);
    let mut single_last_blocks = Vec::new();
    if last_is_user {
        let max_last_bytes = single_remaining.saturating_sub(24_000).max(20_000);
        single_last_blocks =
            fit_blocks_to_budget(raw_last_blocks.clone(), single_remaining.min(max_last_bytes));
        let last_bytes: usize = single_last_blocks
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .map(str::len)
            .sum();
        single_remaining = single_remaining.saturating_sub(last_bytes + 64);
    }

    let single_history_budget = single_remaining.saturating_sub(512);
    let mut single_selected_rev: Vec<String> = Vec::new();
    let mut single_used_bytes = 0usize;
    let mut single_omitted_count = 0usize;

    for i in (0..history_end).rev() {
        let entry = format_history_entry(&messages[i], history_end - 1 - i, false);
        let entry_bytes = entry.len() + 2;
        if single_used_bytes + entry_bytes <= single_history_budget {
            single_selected_rev.push(entry);
            single_used_bytes += entry_bytes;
        } else if single_selected_rev.is_empty() && single_history_budget > 512 {
            single_selected_rev.push(truncate_text_head_tail(&entry, single_history_budget - 128));
            single_omitted_count = i;
            break;
        } else {
            single_omitted_count = i + 1;
            break;
        }
    }

    if single_omitted_count == 0 || max_seed_chunks == 0 {
        let kept_count = single_selected_rev.len();
        single_selected_rev.reverse();
        let (full_note, _, overflow_text) = build_overflow_note(
            messages,
            single_omitted_count,
            kept_count,
            planned_overflow_path,
        );
        if !full_note.is_empty() {
            single_selected_rev.insert(0, full_note);
        }

        let mut final_blocks = Vec::new();
        if let Some(sb) = sys_block {
            final_blocks.push(sb);
        }
        if !single_selected_rev.is_empty() {
            let footer = if last_is_user {
                "Continue the conversation naturally based on the latest user message below:"
            } else {
                "Continue the conversation naturally from the history above."
            };
            final_blocks.push(json!({
                "type": "text",
                "text": format!("<conversation_history>\n{}\n</conversation_history>\n\n{footer}", single_selected_rev.join("\n\n")),
            }));
        }
        if last_is_user {
            final_blocks.extend(single_last_blocks);
        }
        if final_blocks.is_empty() {
            final_blocks.push(json!({ "type": "text", "text": "" }));
        }
        return InitialTransferPlan {
            seed_chunks: Vec::new(),
            final_blocks,
            omitted_count: single_omitted_count,
            overflow_archive_text: overflow_text,
        };
    }

    // 2. Multi-turn seeding path.
    let mut final_last_blocks = Vec::new();
    let mut final_last_bytes = 0usize;
    if last_is_user {
        let max_last_bytes = max_bytes.saturating_sub(24_000).max(20_000);
        final_last_blocks = fit_blocks_to_budget(raw_last_blocks, max_bytes.min(max_last_bytes));
        final_last_bytes = final_last_blocks
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .map(str::len)
            .sum();
    }

    let final_history_budget = max_bytes.saturating_sub(final_last_bytes + 1_024).max(4_000);
    let other_chunk_budget = seed_chunk_bytes.saturating_sub(1_024).max(24_000);
    let first_chunk_budget = seed_chunk_bytes
        .saturating_sub(sys_bytes + 1_280)
        .max(24_000);

    struct EntryItem {
        entry: String,
        bytes: usize,
    }

    let mut final_entries_rev: Vec<EntryItem> = Vec::new();
    let mut final_used = 0usize;
    let mut cursor: isize = history_end as isize - 1;

    while cursor >= 0 {
        let idx = cursor as usize;
        let entry = format_history_entry(&messages[idx], history_end - 1 - idx, true);
        let entry_bytes = entry.len() + 2;
        if final_used + entry_bytes <= final_history_budget {
            final_entries_rev.push(EntryItem {
                entry,
                bytes: entry_bytes,
            });
            final_used += entry_bytes;
            cursor -= 1;
        } else if final_entries_rev.is_empty() && final_history_budget > 512 {
            let trimmed = truncate_text_head_tail(&entry, final_history_budget - 128);
            let bytes = trimmed.len() + 2;
            final_entries_rev.push(EntryItem {
                entry: trimmed,
                bytes,
            });
            cursor -= 1;
            break;
        } else {
            break;
        }
    }

    let mut seed_buckets_rev: Vec<Vec<EntryItem>> = Vec::new();
    while cursor >= 0 && seed_buckets_rev.len() < max_seed_chunks {
        let mut bucket_rev: Vec<EntryItem> = Vec::new();
        let mut bucket_used = 0usize;
        while cursor >= 0 {
            let idx = cursor as usize;
            let entry = format_history_entry(&messages[idx], history_end - 1 - idx, true);
            let entry_bytes = entry.len() + 2;
            if bucket_used + entry_bytes <= other_chunk_budget {
                bucket_rev.push(EntryItem {
                    entry,
                    bytes: entry_bytes,
                });
                bucket_used += entry_bytes;
                cursor -= 1;
            } else if bucket_rev.is_empty() && other_chunk_budget > 512 {
                let trimmed = truncate_text_head_tail(&entry, other_chunk_budget - 128);
                let bytes = trimmed.len() + 2;
                bucket_rev.push(EntryItem {
                    entry: trimmed,
                    bytes,
                });
                cursor -= 1;
                break;
            } else {
                break;
            }
        }
        if bucket_rev.is_empty() {
            break;
        }
        bucket_rev.reverse();
        seed_buckets_rev.push(bucket_rev);
    }

    let mut omitted_count = (cursor + 1).max(0) as usize;
    seed_buckets_rev.reverse();
    let mut seed_buckets = seed_buckets_rev;

    // If all history fit into `final_entries_rev` (leaving `seed_buckets` empty), `sys_block` would
    // otherwise be prepended onto `final_blocks`, potentially exceeding `max_bytes` (~191 KB cliff).
    // Peel oldest entries into Seed Chunk 1 (or trim/omit when max_seed_chunks == 0) to guarantee
    // `final_blocks` stays strictly within `max_bytes`.
    if seed_buckets.is_empty() && sys_block.is_some() {
        let overhead = sys_bytes + final_last_bytes + 1_024;
        if overhead + final_used > max_bytes {
            let max_final_hist = max_bytes.saturating_sub(overhead);
            let mut peeled = Vec::new();
            while final_entries_rev.len() > 1 && final_used > max_final_hist {
                if let Some(oldest) = final_entries_rev.pop() {
                    final_used = final_used.saturating_sub(oldest.bytes);
                    peeled.push(oldest);
                }
            }
            if !peeled.is_empty() {
                if max_seed_chunks > 0 {
                    let mut kept_seed_rev = Vec::new();
                    let mut seed_used = 0usize;
                    let mut dropped = 0usize;
                    for j in (0..peeled.len()).rev() {
                        if seed_used + peeled[j].bytes <= first_chunk_budget {
                            seed_used += peeled[j].bytes;
                            kept_seed_rev.push(EntryItem {
                                entry: peeled[j].entry.clone(),
                                bytes: peeled[j].bytes,
                            });
                        } else {
                            dropped = j + 1;
                            break;
                        }
                    }
                    if !kept_seed_rev.is_empty() {
                        kept_seed_rev.reverse();
                        seed_buckets.push(kept_seed_rev);
                        omitted_count += dropped;
                    } else {
                        omitted_count += peeled.len();
                    }
                } else {
                    omitted_count += peeled.len();
                }
            }
            if seed_buckets.is_empty() && final_entries_rev.len() == 1 && final_used > max_final_hist
            {
                if max_final_hist > 256 {
                    let trimmed =
                        truncate_text_head_tail(&final_entries_rev[0].entry, max_final_hist - 128);
                    let bytes = trimmed.len() + 2;
                    final_entries_rev[0] = EntryItem {
                        entry: trimmed,
                        bytes,
                    };
                } else {
                    final_entries_rev.clear();
                    omitted_count += 1;
                }
            }
        }
    }

    if !seed_buckets.is_empty() {
        let mut first_bytes: usize = seed_buckets[0].iter().map(|x| x.bytes).sum();
        if first_bytes > first_chunk_budget {
            let mut peeled = Vec::new();
            while seed_buckets[0].len() > 1 && first_bytes > first_chunk_budget {
                let item = seed_buckets[0].remove(0);
                first_bytes = first_bytes.saturating_sub(item.bytes);
                peeled.push(item);
            }
            if seed_buckets[0].len() == 1 && first_bytes > first_chunk_budget {
                let trimmed =
                    truncate_text_head_tail(&seed_buckets[0][0].entry, first_chunk_budget - 128);
                let bytes = trimmed.len() + 2;
                seed_buckets[0][0] = EntryItem {
                    entry: trimmed,
                    bytes,
                };
            }
            if !peeled.is_empty() {
                if seed_buckets.len() < max_seed_chunks {
                    let mut new_first_rev = Vec::new();
                    let mut new_first_bytes = 0usize;
                    let mut dropped = 0usize;
                    for j in (0..peeled.len()).rev() {
                        if new_first_bytes + peeled[j].bytes <= first_chunk_budget {
                            new_first_bytes += peeled[j].bytes;
                            new_first_rev.push(EntryItem {
                                entry: peeled[j].entry.clone(),
                                bytes: peeled[j].bytes,
                            });
                        } else {
                            dropped = j + 1;
                            break;
                        }
                    }
                    if !new_first_rev.is_empty() {
                        new_first_rev.reverse();
                        seed_buckets.insert(0, new_first_rev);
                        omitted_count += dropped;
                    } else {
                        omitted_count += peeled.len();
                    }
                } else {
                    omitted_count += peeled.len();
                }
            }
        }
    }

    final_entries_rev.reverse();
    let final_entries: Vec<String> = final_entries_rev.into_iter().map(|x| x.entry).collect();
    let total_kept = final_entries.len() + seed_buckets.iter().map(Vec::len).sum::<usize>();
    let (full_note, short_note, overflow_text) = build_overflow_note(
        messages,
        omitted_count,
        total_kept,
        planned_overflow_path,
    );

    let total_parts = seed_buckets.len() + 1;
    let seed_chunks: Vec<Vec<Value>> = seed_buckets
        .into_iter()
        .enumerate()
        .map(|(idx, bucket)| {
            let part_num = idx + 1;
            let mut parts: Vec<String> = bucket.into_iter().map(|x| x.entry).collect();
            if idx == 0 && !full_note.is_empty() {
                parts.insert(0, full_note.clone());
            }
            let mut blocks = Vec::new();
            if idx == 0 {
                if let Some(ref sb) = sys_block {
                    blocks.push(sb.clone());
                }
            }
            blocks.push(json!({
                "type": "text",
                "text": format!(
                    "<conversation_history_part part=\"{part_num}\" total=\"{total_parts}\">\n{}\n</conversation_history_part>\n\nContext transfer part {part_num}/{total_parts}. Do NOT call any tools, do NOT analyze, and do NOT answer any questions yet — acknowledge receipt by replying with ONLY \"OK\".",
                    parts.join("\n\n")
                ),
            }));
            blocks
        })
        .collect();

    let mut final_blocks = Vec::new();
    if seed_chunks.is_empty() {
        if let Some(sb) = sys_block {
            final_blocks.push(sb);
        }
    }
    let mut final_parts = final_entries;
    if !short_note.is_empty() && !seed_chunks.is_empty() {
        final_parts.insert(0, short_note);
    } else if !full_note.is_empty() && seed_chunks.is_empty() {
        final_parts.insert(0, full_note);
    }
    if !final_parts.is_empty() {
        let footer = if last_is_user {
            "Continue the conversation naturally based on the latest user message below:"
        } else {
            "Continue the conversation naturally from the history above."
        };
        let tag = if !seed_chunks.is_empty() {
            format!(
                "<conversation_history_part part=\"{total_parts}\" total=\"{total_parts}\">\n{}\n</conversation_history_part>",
                final_parts.join("\n\n")
            )
        } else {
            format!(
                "<conversation_history>\n{}\n</conversation_history>",
                final_parts.join("\n\n")
            )
        };
        final_blocks.push(json!({ "type": "text", "text": format!("{tag}\n\n{footer}") }));
    }
    if last_is_user {
        final_blocks.extend(final_last_blocks);
    }
    if final_blocks.is_empty() {
        final_blocks.push(json!({ "type": "text", "text": "" }));
    }

    InitialTransferPlan {
        seed_chunks,
        final_blocks,
        omitted_count,
        overflow_archive_text: overflow_text,
    }
}

fn build_overflow_note(
    messages: &[Value],
    omitted_count: usize,
    kept_count: usize,
    planned_overflow_path: Option<&str>,
) -> (String, String, Option<String>) {
    if omitted_count == 0 {
        return (String::new(), String::new(), None);
    }
    let mut archive_text = None;
    let mut archive_path = None;
    if let Some(path) = planned_overflow_path {
        let txt = format_overflow_archive(&messages[..omitted_count.min(messages.len())]);
        if !txt.is_empty() {
            archive_text = Some(txt);
            archive_path = Some(path);
        }
    }
    let archive_suffix = archive_path
        .map(|p| {
            format!(
                " Full omitted earlier history was archived to {p} — use Read or Grep on that file if you need details from earlier in the conversation."
            )
        })
        .unwrap_or_default();
    let full_note = format!(
        "[Note: {omitted_count} earlier message(s) omitted to stay within context transfer limit; showing the {kept_count} most recent turns.{archive_suffix}]"
    );
    let short_note = archive_path
        .map(|p| format!("[Note: {omitted_count} earliest message(s) before part 1 are archived at {p}.]"))
        .unwrap_or_default();
    (full_note, short_note, archive_text)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversationFingerprint {
    pub exact_prefix_hash: String,
    pub root_anchor_hash: String,
    pub tail_anchor_hash: String,
    pub msg_count: usize,
}

fn normalize_message_for_fingerprint(m: &Value) -> Value {
    let role = m.get("role").and_then(Value::as_str).unwrap_or("");
    let raw_blocks: Vec<Value> = match m.get("content") {
        Some(Value::String(s)) => vec![json!({ "type": "text", "text": s })],
        Some(Value::Array(arr)) => arr.clone(),
        Some(other) => vec![json!({ "type": "text", "text": value_to_plain_string(other) })],
        None => vec![json!({ "type": "text", "text": "" })],
    };

    let mut kept: Vec<Value> = Vec::new();
    for b in raw_blocks {
        let Some(obj) = b.as_object() else {
            continue;
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if kind == "thinking" {
            continue;
        }
        match kind {
            "text" => {
                let text = obj.get("text").and_then(Value::as_str).unwrap_or("");
                if let Some(last) = kept.last_mut() {
                    if last.get("type").and_then(Value::as_str) == Some("text") {
                        if let Some(prev) = last.get("text").and_then(Value::as_str) {
                            let merged = format!("{prev}{text}");
                            last.as_object_mut()
                                .unwrap()
                                .insert("text".into(), Value::String(merged));
                            continue;
                        }
                    }
                }
                kept.push(json!({ "type": "text", "text": text }));
            }
            "tool_use" => {
                kept.push(json!({
                    "type": "tool_use",
                    "id": obj.get("id").cloned().unwrap_or(Value::Null),
                    "name": obj.get("name").cloned().unwrap_or(Value::Null),
                    "input": obj.get("input").cloned().unwrap_or_else(|| json!({})),
                }));
            }
            "tool_result" => {
                kept.push(json!({
                    "type": "tool_result",
                    "id": obj.get("tool_use_id").cloned().unwrap_or(Value::Null),
                    "is_error": obj.get("is_error").and_then(Value::as_bool).unwrap_or(false),
                    "contentHash": hash_value(obj.get("content").unwrap_or(&Value::Null)),
                }));
            }
            "image" | "document" => {
                kept.push(json!({
                    "type": kind,
                    "sourceHash": hash_value(obj.get("source").unwrap_or(&Value::Null)),
                }));
            }
            _ => {
                kept.push(json!({
                    "type": kind,
                    "rawHash": hash_value(&b),
                }));
            }
        }
    }
    json!({ "role": role, "content": kept })
}

fn strip_system_reminders(text: &str) -> String {
    if !text.contains("<system-reminder>") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<system-reminder>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<system-reminder>".len()..];
        if let Some(end) = after.find("</system-reminder>") {
            rest = &after[end + "</system-reminder>".len()..];
        } else {
            out.push_str(&rest[start..]);
            return out.trim().to_string();
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

pub fn compute_conversation_fingerprint(msgs: &[Value]) -> Option<ConversationFingerprint> {
    if msgs.is_empty() {
        return None;
    }
    let normalized: Vec<Value> = msgs.iter().map(normalize_message_for_fingerprint).collect();
    let exact_prefix_hash = hash_value(&Value::Array(normalized.clone()));

    let mut root_anchor_source = normalized[0].clone();
    for nm in &normalized {
        if nm.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        if let Some(arr) = nm.get("content").and_then(Value::as_array) {
            let cleaned: Vec<String> = arr
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .map(strip_system_reminders)
                .filter(|s| !s.is_empty())
                .collect();
            if !cleaned.is_empty() {
                root_anchor_source = json!({
                    "role": "user",
                    "rootText": cleaned.join("\n"),
                });
                break;
            }
        }
    }
    let root_anchor_hash = hash_value(&root_anchor_source);

    let tail_start = normalized.len().saturating_sub(4);
    let tail_anchor_hash = hash_value(&Value::Array(normalized[tail_start..].to_vec()));

    Some(ConversationFingerprint {
        exact_prefix_hash,
        root_anchor_hash,
        tail_anchor_hash,
        msg_count: msgs.len(),
    })
}

pub fn estimate_content_tokens(content: Option<&Value>) -> u64 {
    let Some(c) = content else {
        return 0;
    };
    if c.is_null() {
        return 0;
    }
    if let Some(s) = c.as_str() {
        return (s.len() as u64).div_ceil(4);
    }
    let Some(arr) = c.as_array() else {
        return (value_to_plain_string(c).len() as u64).div_ceil(4);
    };

    let mut tokens = 0u64;
    for b in arr {
        let Some(obj) = b.as_object() else {
            continue;
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "text" => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    tokens += (t.len() as u64).div_ceil(4);
                }
            }
            "thinking" | "redacted_thinking" => {}
            "image" => tokens += 1000,
            "document" => {
                if let Some(src) = obj.get("source").and_then(Value::as_object) {
                    let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
                    if stype == "text" {
                        if let Some(data) = src.get("data").and_then(Value::as_str) {
                            tokens += (data.len() as u64).div_ceil(4);
                            continue;
                        }
                    }
                    let raw_len = src
                        .get("data")
                        .and_then(Value::as_str)
                        .map(str::len)
                        .unwrap_or(0) as u64;
                    tokens += raw_len.div_ceil(100).clamp(500, 4000);
                } else {
                    tokens += 500;
                }
            }
            "tool_use" => {
                let name_len = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::len)
                    .unwrap_or(0) as u64;
                let input_len = obj
                    .get("input")
                    .map(|v| serde_json::to_string(v).map(|s| s.len()).unwrap_or(0))
                    .unwrap_or(0) as u64;
                tokens += (name_len + input_len + 24).div_ceil(4);
            }
            "tool_result" => {
                tokens += 16 + estimate_content_tokens(obj.get("content"));
            }
            _ => {
                let len = serde_json::to_string(b).map(|s| s.len()).unwrap_or(0) as u64;
                tokens += len.div_ceil(4).min(1000);
            }
        }
    }
    tokens
}

pub fn estimate_tokens(body: &Value) -> u64 {
    let mut tokens = 0u64;
    if let Some(sys) = body.get("system") {
        tokens += estimate_content_tokens(Some(sys));
    }
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        if !tools.is_empty() {
            let len = serde_json::to_string(tools).map(|s| s.len()).unwrap_or(0) as u64;
            tokens += len.div_ceil(4);
        }
    }
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for m in msgs {
            tokens += 4 + estimate_content_tokens(m.get("content"));
        }
    }
    tokens.max(1)
}

pub fn estimate_acp_prompt_tokens(prompt_blocks: &[Value], tools: &[Value]) -> u64 {
    let mut tokens = 3000u64; // base agy system prompt overhead
    if !tools.is_empty() {
        let len = serde_json::to_string(tools).map(|s| s.len()).unwrap_or(0) as u64;
        tokens += len.div_ceil(4);
    }
    for b in prompt_blocks {
        match b.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    tokens += (t.len() as u64).div_ceil(4);
                }
            }
            Some("image") => tokens += 1000,
            _ => {}
        }
    }
    tokens.max(1)
}

#[derive(Debug, Clone, Default)]
pub struct TurnUsage {
    pub input_tokens: Option<u64>,
    pub cached_read_tokens: Option<u64>,
    pub cached_write_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
}

impl TurnUsage {
    pub fn from_acp_json(val: Option<&Value>) -> Option<Self> {
        let obj = val?.as_object()?;
        Some(Self {
            input_tokens: obj.get("inputTokens").and_then(Value::as_u64),
            cached_read_tokens: obj.get("cachedReadTokens").and_then(Value::as_u64),
            cached_write_tokens: obj.get("cachedWriteTokens").and_then(Value::as_u64),
            output_tokens: obj.get("outputTokens").and_then(Value::as_u64),
        })
    }

    pub fn prompt_sum(&self) -> u64 {
        self.input_tokens.unwrap_or(0)
            + self.cached_read_tokens.unwrap_or(0)
            + self.cached_write_tokens.unwrap_or(0)
    }
}

/// Normalize `session/prompt`'s cumulative multi-tool usage against `usage_update.used`.
pub fn normalize_turn_usage(
    raw_usage: Option<TurnUsage>,
    acp_used_tokens: u64,
    writer_output_chars: usize,
) -> Option<TurnUsage> {
    let raw_prompt_sum = raw_usage.as_ref().map(TurnUsage::prompt_sum).unwrap_or(0);
    let est_step_out = ((writer_output_chars as u64).div_ceil(4)).max(1);

    if let Some(ref raw) = raw_usage {
        let ceiling = ((acp_used_tokens as f64) * 1.15).ceil() as u64;
        if acp_used_tokens == 0 || raw_prompt_sum <= ceiling {
            return Some(raw.clone());
        }
    }

    if acp_used_tokens > 0 {
        let input_part = acp_used_tokens.saturating_sub(est_step_out).max(1);
        let cached_ratio = if raw_prompt_sum > 0 {
            let raw_cached = raw_usage
                .as_ref()
                .and_then(|r| r.cached_read_tokens)
                .unwrap_or(0) as f64;
            (raw_cached / raw_prompt_sum as f64).clamp(0.0, 0.95)
        } else {
            0.0
        };
        let cached_read = ((input_part as f64) * cached_ratio).round() as u64;
        let input_tokens = input_part.saturating_sub(cached_read).max(1);
        return Some(TurnUsage {
            input_tokens: Some(input_tokens),
            cached_read_tokens: Some(cached_read),
            cached_write_tokens: Some(0),
            output_tokens: Some(est_step_out),
        });
    }

    raw_usage
}

// =============================================================================
// HTTP Body & Unified Anthropic ResponseWriter (SSE + Non-Streaming JSON)
// =============================================================================

pub struct DisconnectGuard {
    finished: Arc<AtomicBool>,
    on_disconnect: Option<Box<dyn FnOnce() + Send + 'static>>,
}

impl Drop for DisconnectGuard {
    fn drop(&mut self) {
        if !self.finished.load(Ordering::Acquire) {
            if let Some(cb) = self.on_disconnect.take() {
                cb();
            }
        }
    }
}

const SSE_CHANNEL_CAPACITY: usize = 1024;

pub struct SseBody {
    rx: mpsc::Receiver<Bytes>,
    _guard: DisconnectGuard,
}

impl Body for SseBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(Frame::data(chunk)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

pub enum BridgeBody {
    Full(Full<Bytes>),
    Stream(SseBody),
}

impl BridgeBody {
    pub fn from_bytes(bytes: impl Into<Bytes>) -> Self {
        Self::Full(Full::new(bytes.into()))
    }
}

impl Body for BridgeBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.get_mut() {
            BridgeBody::Full(full) => Pin::new(full).poll_frame(cx),
            BridgeBody::Stream(stream) => Pin::new(stream).poll_frame(cx),
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            BridgeBody::Full(full) => full.is_end_stream(),
            BridgeBody::Stream(_) => false,
        }
    }

    fn size_hint(&self) -> SizeHint {
        match self {
            BridgeBody::Full(full) => full.size_hint(),
            BridgeBody::Stream(_) => SizeHint::default(),
        }
    }
}

pub fn json_response(status: StatusCode, payload: &Value) -> Response<BridgeBody> {
    let body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(BridgeBody::from_bytes(body))
        .unwrap()
}

pub fn error_response(status: StatusCode, error_type: &str, message: &str) -> Response<BridgeBody> {
    json_response(
        status,
        &json!({
            "type": "error",
            "error": {
                "type": error_type,
                "message": message,
            }
        }),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CurrentBlock {
    Thinking,
    Text,
}

enum ResponseSink {
    Pending(oneshot::Sender<Response<BridgeBody>>),
    Streaming(mpsc::Sender<Bytes>),
    Closed,
}

struct WriterInner {
    model: String,
    stream: bool,
    thinking_enabled: bool,
    estimated_input_tokens: u64,
    message_id: String,
    started: bool,
    finished: bool,
    block_index: i64,
    current_block: Option<CurrentBlock>,
    collected_blocks: Vec<Value>,
    text_buffer: String,
    thinking_buffer: String,
    output_chars: usize,
    sink: ResponseSink,
    stream_finished_flag: Arc<AtomicBool>,
    on_disconnect: Option<Box<dyn FnOnce() + Send + 'static>>,
    ping_handle: Option<tokio::task::JoinHandle<()>>,
}

pub struct AnthropicResponseWriter {
    pub id: u64,
    inner: Arc<Mutex<WriterInner>>,
}

static NEXT_WRITER_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl AnthropicResponseWriter {
    pub fn new(
        model: String,
        stream: bool,
        thinking_enabled: bool,
        estimated_input_tokens: u64,
    ) -> (Arc<Self>, oneshot::Receiver<Response<BridgeBody>>) {
        let (tx, rx) = oneshot::channel();
        let writer = Arc::new(Self {
            id: NEXT_WRITER_ID.fetch_add(1, Ordering::Relaxed),
            inner: Arc::new(Mutex::new(WriterInner {
                model,
                stream,
                thinking_enabled,
                estimated_input_tokens: estimated_input_tokens.max(1),
                message_id: make_message_id(),
                started: false,
                finished: false,
                block_index: -1,
                current_block: None,
                collected_blocks: Vec::new(),
                text_buffer: String::new(),
                thinking_buffer: String::new(),
                output_chars: 0,
                sink: ResponseSink::Pending(tx),
                stream_finished_flag: Arc::new(AtomicBool::new(false)),
                on_disconnect: None,
                ping_handle: None,
            })),
        });
        (writer, rx)
    }

    pub fn set_on_disconnect(&self, cb: impl FnOnce() + Send + 'static) {
        let mut g = self.inner.lock().unwrap();
        g.on_disconnect = Some(Box::new(cb));
    }

    pub fn clear_on_disconnect(&self) {
        let mut g = self.inner.lock().unwrap();
        g.on_disconnect = None;
        g.stream_finished_flag.store(true, Ordering::Release);
    }

    pub fn is_stream(&self) -> bool {
        self.inner.lock().unwrap().stream
    }

    pub fn is_started(&self) -> bool {
        self.inner.lock().unwrap().started
    }

    pub fn is_finished(&self) -> bool {
        self.inner.lock().unwrap().finished
    }

    pub fn output_chars(&self) -> usize {
        self.inner.lock().unwrap().output_chars
    }

    pub fn set_estimated_input_tokens(&self, tokens: u64) {
        if tokens > 0 {
            self.inner.lock().unwrap().estimated_input_tokens = tokens;
        }
    }

    pub fn start(&self, input_tokens_override: Option<u64>) {
        let pending_send = {
            let mut g = self.inner.lock().unwrap();
            Self::start_locked(&self.inner, &mut g, input_tokens_override)
        };
        if let Some((resp_tx, resp)) = pending_send {
            let _ = resp_tx.send(resp);
        }
    }

    fn start_locked(
        inner_arc: &Arc<Mutex<WriterInner>>,
        g: &mut WriterInner,
        input_tokens_override: Option<u64>,
    ) -> Option<(oneshot::Sender<Response<BridgeBody>>, Response<BridgeBody>)> {
        if g.started || g.finished {
            return None;
        }
        g.started = true;
        let input_tokens = input_tokens_override.unwrap_or(g.estimated_input_tokens);
        if g.stream {
            let (tx, rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
            let guard = DisconnectGuard {
                finished: Arc::clone(&g.stream_finished_flag),
                on_disconnect: g.on_disconnect.take(),
            };
            let body = BridgeBody::Stream(SseBody { rx, _guard: guard });
            let resp = Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .header(header::CACHE_CONTROL, "no-cache, no-transform")
                .header(header::CONNECTION, "keep-alive")
                .header("x-accel-buffering", "no")
                .body(body)
                .unwrap();

            let msg_start = format_sse(
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": g.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": g.model,
                        "content": [],
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": {
                            "input_tokens": input_tokens,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 1,
                        }
                    }
                }),
            );
            let _ = tx.try_send(msg_start);

            // Ping task locks `inner` briefly on each tick so it can NEVER send `event: ping` after `message_stop`.
            let inner_weak = Arc::downgrade(inner_arc);
            g.ping_handle = Some(tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_millis(SSE_PING_INTERVAL_MS));
                interval.tick().await; // skip immediate tick
                loop {
                    interval.tick().await;
                    let Some(inner) = inner_weak.upgrade() else {
                        break;
                    };
                    let mut guard = inner.lock().unwrap();
                    if guard.finished || guard.stream_finished_flag.load(Ordering::Acquire) {
                        break;
                    }
                    let ping = Bytes::from_static(b"event: ping\ndata: {\"type\":\"ping\"}\n\n");
                    match guard.sink {
                        ResponseSink::Streaming(ref tx) => {
                            if tx.try_send(ping).is_err() {
                                guard.sink = ResponseSink::Closed;
                                break;
                            }
                        }
                        _ => break,
                    }
                }
            }));

            let old = std::mem::replace(&mut g.sink, ResponseSink::Streaming(tx));
            if let ResponseSink::Pending(resp_tx) = old {
                return Some((resp_tx, resp));
            }
        }
        None
    }

    /// Returns `false` if the writer was already finished (so caller can buffer the update).
    pub fn write_thinking(&self, text: &str) -> bool {
        if text.is_empty() {
            return true;
        }
        let (ok, pending_send) = {
            let mut g = self.inner.lock().unwrap();
            if g.finished {
                return false;
            }
            if !g.thinking_enabled {
                return true;
            }
            let pending_send = if !g.started {
                Self::start_locked(&self.inner, &mut g, None)
            } else {
                None
            };
            if g.current_block != Some(CurrentBlock::Thinking) {
                Self::close_current_block_locked(&mut g);
                g.block_index += 1;
                g.current_block = Some(CurrentBlock::Thinking);
                g.thinking_buffer.clear();
                if g.stream {
                    let idx = g.block_index;
                    Self::send_sse_locked(
                        &mut g,
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": { "type": "thinking", "thinking": "", "signature": "" }
                        }),
                    );
                }
            }
            g.thinking_buffer.push_str(text);
            g.output_chars += text.chars().count();
            if g.stream {
                let idx = g.block_index;
                Self::send_sse_locked(
                    &mut g,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "thinking_delta", "thinking": text }
                    }),
                );
            }
            (true, pending_send)
        };
        if let Some((resp_tx, resp)) = pending_send {
            let _ = resp_tx.send(resp);
        }
        ok
    }

    /// Returns `false` if the writer was already finished (so caller can buffer the update).
    pub fn write_text(&self, text: &str) -> bool {
        if text.is_empty() {
            return true;
        }
        let (ok, pending_send) = {
            let mut g = self.inner.lock().unwrap();
            if g.finished {
                return false;
            }
            let pending_send = if !g.started {
                Self::start_locked(&self.inner, &mut g, None)
            } else {
                None
            };
            if g.current_block != Some(CurrentBlock::Text) {
                Self::close_current_block_locked(&mut g);
                g.block_index += 1;
                g.current_block = Some(CurrentBlock::Text);
                g.text_buffer.clear();
                if g.stream {
                    let idx = g.block_index;
                    Self::send_sse_locked(
                        &mut g,
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": { "type": "text", "text": "" }
                        }),
                    );
                }
            }
            g.text_buffer.push_str(text);
            g.output_chars += text.chars().count();
            if g.stream {
                let idx = g.block_index;
                Self::send_sse_locked(
                    &mut g,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "text_delta", "text": text }
                    }),
                );
            }
            (true, pending_send)
        };
        if let Some((resp_tx, resp)) = pending_send {
            let _ = resp_tx.send(resp);
        }
        ok
    }

    pub fn write_tool_use(&self, id: &str, name: &str, input: &Value) {
        let pending_send = {
            let mut g = self.inner.lock().unwrap();
            if g.finished {
                return;
            }
            let pending_send = if !g.started {
                Self::start_locked(&self.inner, &mut g, None)
            } else {
                None
            };
            Self::close_current_block_locked(&mut g);

            let safe_input = if input.is_object() {
                input.clone()
            } else {
                json!({})
            };
            let serialized = serde_json::to_string(&safe_input).unwrap_or_else(|_| "{}".to_string());
            g.output_chars += serialized.chars().count() + name.chars().count();
            g.block_index += 1;
            g.collected_blocks.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": safe_input,
            }));

            if g.stream {
                let idx = g.block_index;
                Self::send_sse_locked(
                    &mut g,
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": { "type": "tool_use", "id": id, "name": name, "input": {} }
                    }),
                );
                Self::send_sse_locked(
                    &mut g,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "input_json_delta", "partial_json": serialized }
                    }),
                );
                Self::send_sse_locked(
                    &mut g,
                    "content_block_stop",
                    &json!({
                        "type": "content_block_stop",
                        "index": idx,
                    }),
                );
            }
            pending_send
        };
        if let Some((resp_tx, resp)) = pending_send {
            let _ = resp_tx.send(resp);
        }
    }

    pub fn finish(&self, stop_reason: &str, usage: Option<TurnUsage>) -> Vec<Value> {
        let (blocks, pending_start, pending_final) = {
            let mut g = self.inner.lock().unwrap();
            if g.finished {
                return Self::snapshot_blocks(&g);
            }
            if let Some(h) = g.ping_handle.take() {
                h.abort();
            }
            let pending_start = if !g.started {
                Self::start_locked(&self.inner, &mut g, None)
            } else {
                None
            };
            Self::close_current_block_locked(&mut g);

            if g.collected_blocks.is_empty() && stop_reason == "end_turn" {
                g.block_index += 1;
                g.collected_blocks.push(json!({ "type": "text", "text": "" }));
                if g.stream {
                    let idx = g.block_index;
                    Self::send_sse_locked(
                        &mut g,
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": { "type": "text", "text": "" }
                        }),
                    );
                    Self::send_sse_locked(
                        &mut g,
                        "content_block_stop",
                        &json!({
                            "type": "content_block_stop",
                            "index": idx,
                        }),
                    );
                }
            }

            g.finished = true;
            g.stream_finished_flag.store(true, Ordering::Release);
            g.on_disconnect = None;

            let est_out = ((g.output_chars as u64).div_ceil(4)).max(1);
            let usage_json = json!({
                "input_tokens": usage.as_ref().and_then(|u| u.input_tokens).unwrap_or(g.estimated_input_tokens),
                "cache_creation_input_tokens": usage.as_ref().and_then(|u| u.cached_write_tokens).unwrap_or(0),
                "cache_read_input_tokens": usage.as_ref().and_then(|u| u.cached_read_tokens).unwrap_or(0),
                "output_tokens": usage.as_ref().and_then(|u| u.output_tokens).unwrap_or(est_out).max(1),
            });

            let blocks = g.collected_blocks.clone();
            let sink = std::mem::replace(&mut g.sink, ResponseSink::Closed);
            let pending_final = match sink {
                ResponseSink::Streaming(tx) => {
                    let _ = tx.try_send(format_sse(
                        "message_delta",
                        &json!({
                            "type": "message_delta",
                            "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
                            "usage": usage_json,
                        }),
                    ));
                    let _ = tx.try_send(format_sse("message_stop", &json!({ "type": "message_stop" })));
                    None
                }
                ResponseSink::Pending(resp_tx) => {
                    let payload = json!({
                        "id": g.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": g.model,
                        "content": blocks,
                        "stop_reason": stop_reason,
                        "stop_sequence": Value::Null,
                        "usage": usage_json,
                    });
                    Some((resp_tx, json_response(StatusCode::OK, &payload)))
                }
                ResponseSink::Closed => None,
            };
            (blocks, pending_start, pending_final)
        };
        if let Some((resp_tx, resp)) = pending_start {
            let _ = resp_tx.send(resp);
        }
        if let Some((resp_tx, resp)) = pending_final {
            let _ = resp_tx.send(resp);
        }
        blocks
    }

    pub fn fail(&self, status: StatusCode, error_type: &str, message: &str) {
        let pending_send = {
            let mut g = self.inner.lock().unwrap();
            if g.finished {
                return;
            }
            if let Some(h) = g.ping_handle.take() {
                h.abort();
            }
            g.finished = true;
            g.stream_finished_flag.store(true, Ordering::Release);
            g.on_disconnect = None;

            let err_obj = json!({
                "type": "error",
                "error": {
                    "type": error_type,
                    "message": message,
                }
            });
            let sink = std::mem::replace(&mut g.sink, ResponseSink::Closed);
            match sink {
                ResponseSink::Streaming(tx) => {
                    let _ = tx.try_send(format_sse("error", &err_obj));
                    None
                }
                ResponseSink::Pending(resp_tx) => Some((resp_tx, json_response(status, &err_obj))),
                ResponseSink::Closed => None,
            }
        };
        if let Some((resp_tx, resp)) = pending_send {
            let _ = resp_tx.send(resp);
        }
    }

    fn snapshot_blocks(g: &WriterInner) -> Vec<Value> {
        let mut blocks = g.collected_blocks.clone();
        match g.current_block {
            Some(CurrentBlock::Thinking) if !g.thinking_buffer.is_empty() => {
                blocks.push(json!({
                    "type": "thinking",
                    "thinking": g.thinking_buffer,
                    "signature": "",
                }));
            }
            Some(CurrentBlock::Text) if !g.text_buffer.is_empty() => {
                blocks.push(json!({
                    "type": "text",
                    "text": g.text_buffer,
                }));
            }
            _ => {}
        }
        blocks
    }

    fn close_current_block_locked(g: &mut WriterInner) {
        let Some(cur) = g.current_block.take() else {
            return;
        };
        match cur {
            CurrentBlock::Thinking => {
                let digest = Sha256::digest(g.thinking_buffer.as_bytes());
                let sig = base64_encode(&digest);
                let sig32: String = sig.chars().take(32).collect();
                let thinking = std::mem::take(&mut g.thinking_buffer);
                g.collected_blocks.push(json!({
                    "type": "thinking",
                    "thinking": thinking,
                    "signature": sig32,
                }));
                if g.stream {
                    let idx = g.block_index;
                    Self::send_sse_locked(
                        g,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": { "type": "signature_delta", "signature": sig32 }
                        }),
                    );
                }
            }
            CurrentBlock::Text => {
                let text = std::mem::take(&mut g.text_buffer);
                g.collected_blocks.push(json!({
                    "type": "text",
                    "text": text,
                }));
            }
        }
        if g.stream {
            let idx = g.block_index;
            Self::send_sse_locked(
                g,
                "content_block_stop",
                &json!({
                    "type": "content_block_stop",
                    "index": idx,
                }),
            );
        }
    }

    fn send_sse_locked(g: &mut WriterInner, event: &str, data: &Value) {
        let should_close = if let ResponseSink::Streaming(ref tx) = g.sink {
            tx.try_send(format_sse(event, data)).is_err()
        } else {
            false
        };
        if should_close {
            g.sink = ResponseSink::Closed;
        }
    }
}

impl Drop for WriterInner {
    fn drop(&mut self) {
        if let Some(h) = self.ping_handle.take() {
            h.abort();
        }
    }
}

fn format_sse(event: &str, data: &Value) -> Bytes {
    let json_str = serde_json::to_string(data).unwrap_or_else(|_| "{}".to_string());
    Bytes::from(format!("event: {event}\ndata: {json_str}\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_billing_header_from_system() {
        let sys = json!([
            { "type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; foo=bar\nYou are Claude." },
            { "type": "text", "text": "Be concise." }
        ]);
        assert_eq!(extract_system_text(Some(&sys)), "You are Claude.\n\nBe concise.");
    }

    #[test]
    fn fingerprint_normalizes_string_and_text_blocks_and_system_reminders() {
        let m1 = vec![
            json!({ "role": "user", "content": "Hello world" }),
            json!({ "role": "assistant", "content": [{ "type": "thinking", "thinking": "hmm", "signature": "abc" }, { "type": "text", "text": "Hi " }, { "type": "text", "text": "there" }] }),
        ];
        let m2 = vec![
            json!({ "role": "user", "content": [{ "type": "text", "text": "Hello world", "cache_control": { "type": "ephemeral" } }] }),
            json!({ "role": "assistant", "content": "Hi there" }),
        ];
        let fp1 = compute_conversation_fingerprint(&m1).unwrap();
        let fp2 = compute_conversation_fingerprint(&m2).unwrap();
        assert_eq!(fp1.exact_prefix_hash, fp2.exact_prefix_hash);
        assert_eq!(fp1.root_anchor_hash, fp2.root_anchor_hash);
        assert_eq!(fp1.tail_anchor_hash, fp2.tail_anchor_hash);
    }

    #[test]
    fn normalizes_inflated_multi_tool_usage() {
        let raw = TurnUsage {
            input_tokens: Some(1000),
            cached_read_tokens: Some(1_200_000),
            cached_write_tokens: Some(0),
            output_tokens: Some(5000),
        };
        let norm = normalize_turn_usage(Some(raw), 150_000, 400).unwrap();
        let total = norm.input_tokens.unwrap()
            + norm.cached_read_tokens.unwrap()
            + norm.output_tokens.unwrap();
        assert_eq!(total, 150_000);
    }

    #[test]
    fn multi_turn_seeding_preserves_head_and_tail_under_budget() {
        let mut msgs = vec![
            json!({ "role": "user", "content": format!("NORTHSTAR_4401 {}", "x".repeat(4_000)) }),
            json!({ "role": "assistant", "content": "Ack northstar." }),
        ];
        for i in 0..40 {
            msgs.push(json!({ "role": "user", "content": format!("Turn {i}: {}", "A".repeat(4_500)) }));
            msgs.push(json!({ "role": "assistant", "content": format!("Reply {i}: {}", "B".repeat(4_500)) }));
        }
        msgs.push(json!({ "role": "user", "content": "FINAL_TAIL_TOKEN_7742" }));
        let plan = plan_initial_acp_transfer(
            &msgs,
            "System instructions",
            MAX_INITIAL_PROMPT_BYTES,
            SEED_CHUNK_BYTES,
            3,
            Some("/tmp/overflow.md"),
        );
        assert!(!plan.seed_chunks.is_empty(), "expected multi-turn seed chunks");
        assert_eq!(plan.omitted_count, 0);
        let all_text: String = plan
            .seed_chunks
            .iter()
            .flatten()
            .chain(plan.final_blocks.iter())
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(all_text.contains("NORTHSTAR_4401"));
        assert!(all_text.contains("FINAL_TAIL_TOKEN_7742"));
    }

    #[tokio::test]
    async fn sse_writer_emits_thinking_signature_text_and_usage() {
        use http_body_util::BodyExt;
        let (writer, rx) = AnthropicResponseWriter::new("gemini-4-neon-xhigh".into(), true, true, 123);
        writer.start(None);
        writer.write_thinking("step 1");
        writer.write_text("hello");
        writer.finish("end_turn", Some(TurnUsage {
            input_tokens: Some(100),
            cached_read_tokens: Some(50),
            cached_write_tokens: Some(0),
            output_tokens: Some(12),
        }));
        let resp = rx.await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("event: message_start"));
        assert!(text.contains("thinking_delta"));
        assert!(text.contains("signature_delta"));
        assert!(text.contains("text_delta"));
        assert!(text.contains("event: message_delta"));
        assert!(text.contains("event: message_stop"));
    }

    #[test]
    fn base64_images_do_not_inflate_token_estimate() {
        let huge = "A".repeat(4_000_000);
        let body = json!({
            "messages": [
                {
                    "role": "assistant",
                    "content": [{ "type": "thinking", "thinking": "x", "signature": huge.clone() }]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": huge } },
                        { "type": "text", "text": "describe" }
                    ]
                }
            ]
        });
        let est = estimate_tokens(&body);
        assert!(est < 5000, "got inflated estimate {est}");
    }

    #[test]
    fn multi_turn_seeding_caps_40kb_system_plus_148kb_history_strictly_under_budget() {
        let sys = "S".repeat(40_000);
        let mut msgs = Vec::new();
        for i in 0..37 {
            msgs.push(json!({ "role": "user", "content": format!("Msg {i}: {}", "A".repeat(2_000)) }));
            msgs.push(json!({ "role": "assistant", "content": format!("Ans {i}: {}", "B".repeat(2_000)) }));
        }
        msgs.push(json!({ "role": "user", "content": format!("Latest: {}", "Z".repeat(5_000)) }));
        let plan = plan_initial_acp_transfer(
            &msgs,
            &sys,
            MAX_INITIAL_PROMPT_BYTES,
            SEED_CHUNK_BYTES,
            5,
            Some("/tmp/overflow.md"),
        );
        let chunk_bytes = |blocks: &[Value]| -> usize {
            blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .map(str::len)
                .sum()
        };
        for chunk in &plan.seed_chunks {
            assert!(
                chunk_bytes(chunk) <= SEED_CHUNK_BYTES + 2_048,
                "seed chunk exceeded budget: {}",
                chunk_bytes(chunk)
            );
        }
        assert!(
            chunk_bytes(&plan.final_blocks) <= MAX_INITIAL_PROMPT_BYTES + 2_048,
            "final blocks exceeded budget: {}",
            chunk_bytes(&plan.final_blocks)
        );
        assert!(
            chunk_bytes(&plan.final_blocks) < 185_000,
            "final blocks approached 191KB truncation cliff: {}",
            chunk_bytes(&plan.final_blocks)
        );
    }

    #[test]
    fn fit_blocks_to_budget_respects_cap_with_400_blocks() {
        let blocks: Vec<Value> = (0..400)
            .map(|i| json!({ "type": "text", "text": format!("Block {i}: {}", "X".repeat(600)) }))
            .collect();
        let fitted = fit_blocks_to_budget(blocks, 24_000);
        let total: usize = fitted
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .map(str::len)
            .sum();
        assert!(total <= 24_000, "fitted blocks exceeded budget: {total}");
    }

    #[test]
    fn anthropic_tool_to_mcp_enforces_object_schema_recursively() {
        let tool = json!({
            "name": "Weird",
            "description": "Test",
            "input_schema": {
                "type": "string",
                "properties": {
                    "nested": { "type": "object" }
                }
            }
        });
        let mcp = anthropic_tool_to_mcp(&tool);
        assert_eq!(mcp["inputSchema"]["type"], "object");
        assert!(mcp["inputSchema"]["properties"]["nested"]["properties"].is_object());
    }

    #[test]
    fn extract_trailing_tool_turn_handles_trailing_system_messages() {
        let msgs = vec![
            json!({ "role": "assistant", "content": [{ "type": "tool_use", "id": "toolu_1", "name": "Read", "input": {} }] }),
            json!({
                "role": "user",
                "content": [
                    { "type": "tool_result", "tool_use_id": "toolu_1", "content": "file body" },
                    { "type": "text", "text": "Also check imports." }
                ]
            }),
            json!({ "role": "system", "content": "Note: foo.rs changed on disk." }),
            json!({ "role": "system", "content": [{ "type": "text", "text": "The task tools haven't been used recently." }] }),
        ];
        let turn = extract_trailing_tool_turn(&msgs).expect("expected trailing tool turn");
        assert_eq!(turn.user_msg_index, 1);
        assert_eq!(turn.tool_results.len(), 1);
        assert_eq!(turn.tool_results[0].tool_use_id, "toolu_1");
        assert!(turn.extra_text.contains("Also check imports."));
        assert!(turn.extra_text.contains("[System]\nNote: foo.rs changed on disk."));
        assert!(turn.extra_text.contains("[System]\nThe task tools haven't been used recently."));

        // Assistant followed directly by system must NOT produce a tool turn.
        let no_tool = vec![
            json!({ "role": "user", "content": "hi" }),
            json!({ "role": "assistant", "content": "hello" }),
            json!({ "role": "system", "content": "<task-notification>done</task-notification>" }),
        ];
        assert!(extract_trailing_tool_turn(&no_tool).is_none());
    }

    #[test]
    fn split_continuation_prefix_handles_trailing_and_interleaved_system_messages() {
        let u1 = json!({ "role": "user", "content": "hi" });
        let a1 = json!({ "role": "assistant", "content": "hello" });
        let u2 = json!({ "role": "user", "content": "next" });
        let s1 = json!({ "role": "system", "content": "<task-notification>done</task-notification>" });

        let m1 = [u1.clone(), a1.clone(), u2.clone()];
        let (p, t) = split_continuation_prefix(&m1).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(t.len(), 1);

        let m2 = [u1.clone(), a1.clone(), u2.clone(), s1.clone()];
        let (p, t) = split_continuation_prefix(&m2).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(t.len(), 2);

        let m3 = [u1.clone(), a1.clone(), s1.clone()];
        let (p, t) = split_continuation_prefix(&m3).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(t.len(), 1);

        let m4 = [u1.clone(), a1.clone(), s1.clone(), u2.clone()];
        let (p, t) = split_continuation_prefix(&m4).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(t.len(), 2);

        // Ending in assistant or lacking a prior assistant turn cannot continue a prefix.
        assert!(split_continuation_prefix(&[u1.clone(), a1.clone()]).is_none());
        assert!(split_continuation_prefix(&[u1.clone(), s1.clone()]).is_none());
        assert!(split_continuation_prefix(&[a1, u2]).is_none());
    }

    #[test]
    fn trailing_messages_and_first_turn_preserve_images_with_trailing_system() {
        let msgs = vec![
            json!({
                "role": "user",
                "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo=" } },
                    { "type": "text", "text": "describe this" }
                ]
            }),
            json!({ "role": "system", "content": "# Environment\nDarwin" }),
        ];
        let plan = plan_initial_acp_transfer(
            &msgs,
            "Be concise.",
            MAX_INITIAL_PROMPT_BYTES,
            SEED_CHUNK_BYTES,
            3,
            None,
        );
        assert!(plan.seed_chunks.is_empty());
        assert!(plan.final_blocks.iter().any(|b| b.get("type").and_then(Value::as_str) == Some("image")));
        assert!(plan.final_blocks.iter().any(|b| {
            b.get("text")
                .and_then(Value::as_str)
                .map(|t| t.contains("[System]\n# Environment"))
                .unwrap_or(false)
        }));
    }
}
