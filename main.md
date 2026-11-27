# agy-bridge

`agy-bridge` is a native Apple Silicon Rust daemon that exposes an Anthropic Messages API (`/v1/messages`) backed by the official Antigravity CLI (`agy acp`), so Claude Code runs natively on Gemini models while only the signed `agy` binary ever talks to Google.

## Product & Intentions

Claude Code keeps 100% of its native harness — `Read`, `Edit`, `Bash`, `Agent`, `Skill`, `Artifact`, hooks, permissions, and parallel subagents — with zero modifications to `~/.claude` or `agy`. Only the official `agy acp` process authenticates and sends requests to Google's backend; `agy-bridge` never replays tokens, spoofs headers, or patches `agy`.

Every turn stays inside a live 1M-context `agy` session with prompt caching and `thoughtSignature` intact, surviving tool loops, Claude Code microcompactions, dynamic `ToolSearch` schema loads, daemon restarts, and Mac reboots without re-sending history or tripping false context limits.

## Engineering Priorities

1. **Zero-copy protocol speed and tiny footprint**: native Rust binary (~5–15 MB RAM vs hundreds of MB in Node/V8), zero artificial tool-batch delay, fast-path `tool_result` routing before any hashing or token estimation, and immediate `agy acp` prewarming.
2. **Session continuity at 1M scale**: Suspend-and-Yield keeps the exact same ACP session alive across tool loops; two-tier fingerprinting (exact prefix + microcompaction-resilient root/tail anchors) reuses warm idle sessions and disk-persisted `session/resume` handles; oversized legacy imports seed across sequential Flash turns below `agy`'s ~191 KB per-prompt ceiling with overflow archived to local `0600` files.
3. **Strict isolation and safety**: loopback-only binding by default (`127.0.0.1` + DNS-rebinding `Host` guard), 192-bit random MCP session URLs, per-session unique `cc_<8hex>` MCP namespaces, ACP permission gatekeeper that denies every built-in `agy` tool and approves only registered host tools, and ephemeral isolation for one-shot side queries (like background-agent progress summaries) so they never seed or pollute the idle pool or disk store.

## Architecture

```
Claude Code ──POST /v1/messages──▶ server (Hyper HTTP/1.1)
                                      │
                                      ▼
                                   router ◀──▶ store (~/.local/state/agy-bridge/sessions.json)
                                   │    ▲
                  session/prompt   │    │  Suspend-and-Yield (tools/call -> tool_use)
                  session/update   ▼    │
                                  acp  broker (127.0.0.1:<ephemeral>/mcp/<192-bit-id>)
                                   │    ▲
                     stdio JSON-RPC│    │ Streamable HTTP MCP
                                   ▼    │
                              official `agy acp` ──▶ Google Cloud Code
```

When Gemini invokes a Claude Code tool (`mcp_cc_<8hex>_<Tool>`), `acp` approves only registered host tools via `session/request_permission`. `agy` calls `tools/call` on `broker`, which suspends that HTTP response on a `oneshot` channel and yields an Anthropic `tool_use` block (`stop_reason: "tool_use"`) to Claude Code. Claude Code runs the tool natively and sends `tool_result` on the next `/v1/messages` request; `router` hits the O(1) fast path, attaches a new SSE writer to the same in-flight `session/prompt`, and resolves the suspended `oneshot` so `agy` continues seamlessly inside the same live turn.

To avoid Cloud Code's server-side 429 filter on Anthropic billing headers and Claude Code system prompts in `systemInstruction`, `anthropic` strips `x-anthropic-billing-header`, sends only the short mandatory `HOST TOOL ROUTING` directive in `_meta.antigravity.systemPrompt.append`, and places `<system-instructions>` in the first user turn. Final `session/prompt` cumulative usage is normalized against `usage_update.used` so multi-tool turns report true context window occupancy instead of summed intermediate steps.

- `main`: CLI (`run`, `start`, `stop`, `restart`, `status`, `logs`), PID lockfile, detached daemonization, health probe, signal handling.
- `config`: environment overrides and `0700` state/sandbox/overflow directory setup.
- `server`: Hyper HTTP/1.1 server, DNS-rebinding guard, optional token auth, `/health`, `/v1/models`, `/v1/messages/count_tokens`, `/v1/messages`.
- `router`: session state machine (`creating`, `seeding`, `switching`, `streaming`, `waiting_tool`, `idle`, `closed`), O(1) tool-resume fast path, side-query classifier, warm/disk session matching, multi-turn seeding, disconnect abort, LRU eviction, TTL GC, proactive idle `agy acp` recycling, metrics.
- `acp`: `agy acp` child lifecycle, stdio JSON-RPC 2.0 multiplexing, strict FIFO `session/update` delivery before `session/prompt` completion, permission gatekeeper, orphaned-session cleanup on timeout, self-healing respawn on wedged `session/new`.
- `broker`: loopback Streamable HTTP MCP server with RAII drop cleanup for suspended `tools/call` waiters.
- `anthropic`: SSE/JSON `ResponseWriter` with 15 s keepalive pings and thinking signatures, content-aware token estimator, multi-turn transfer planner, overflow archiver, two-tier conversation fingerprinter, usage normalizer.
- `store`: atomic `0600` debounced disk persistence (`sessions.json` v2) preserving 1-to-1 `acpSessionId` mapping across restarts and reboots.

## Tech Stack

Rust (`aarch64-apple-darwin`, LTO + stripped release binary), `tokio`, `hyper` 1.x, `serde_json`, `sha2`, `libc` (`proc_pid_rusage` footprint + `arc4random_buf`), macOS `LaunchAgent`, zero Node.js runtime dependency.
