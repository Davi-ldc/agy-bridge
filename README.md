# agy-bridge

Use Gemini on Claude Code by bridging the Anthropic Messages API to the official Antigravity CLI (`agy acp`) via a local Rust MCP daemon.

## How it works

1. Claude Code sends standard Anthropic `POST /v1/messages` requests (including its system prompt and full `tools[]` list) to `http://127.0.0.1:8080`.
2. `agy-bridge` manages the official `agy acp` binary over stdio JSON-RPC 2.0 and exposes each session's exact Claude Code tools via an internal loopback-only Streamable HTTP MCP server.
3. Built-in `agy` tools are denied by the ACP permission gatekeeper (`session/request_permission`), while registered `mcp_cc_*` host tools are auto-approved.
4. When Gemini invokes a host tool, the internal MCP broker suspends that HTTP `tools/call` response on a `oneshot` channel and yields `tool_use` + `stop_reason: "tool_use"` to Claude Code.
5. Claude Code executes the tool natively (`Read`, `Edit`, `Bash`, `Agent`, `Artifact`, `Skill`, etc.) and posts `tool_result` back — `agy-bridge` resolves the suspended `oneshot` so `agy` resumes the exact same live 1M-context session with prompt caching and `thoughtSignature` intact.

## Build & Install

```bash
./scripts/install.sh
agy-bridge start
agy-bridge status
```

Point `~/.claude/settings.json` to `"ANTHROPIC_BASE_URL": "http://localhost:8080"`.

## Tests

```bash
cargo test
node tests/integration.test.mjs
```
