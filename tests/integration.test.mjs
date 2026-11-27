// Live end-to-end integration + adversarial regression tests for the native Rust `agy-bridge` binary
// against real `agy acp` (isolated temp AGY_STATE_DIR — never touches the live daemon on port 8080).

import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BIN = process.env.AGY_BRIDGE_BIN || path.join(ROOT, 'target', 'release', 'agy-bridge');
const TEST_MODEL = 'gemini-3.8-flash-low';
const TEST_STATE_DIR = path.join(os.tmpdir(), `agy-bridge-rs-test-${crypto.randomBytes(6).toString('hex')}`);
const TEST_STORE_PATH = path.join(TEST_STATE_DIR, 'sessions.json');

fs.mkdirSync(TEST_STATE_DIR, { recursive: true, mode: 0o700 });

async function spawnBridge({ maxSeedChunks = 3, storePath = TEST_STORE_PATH, stateDir = TEST_STATE_DIR } = {}) {
  const proc = spawn(BIN, ['run'], {
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      AGY_BRIDGE_HOST: '127.0.0.1',
      AGY_BRIDGE_PORT: '0',
      AGY_STATE_DIR: stateDir,
      AGY_SESSION_STORE_PATH: storePath,
      AGY_MAX_SEED_CHUNKS: String(maxSeedChunks),
      AGY_STORE_FLUSH_MS: '50',
      AGY_DISABLE_PREWARM: '1',
    },
  });

  let stderrBuf = '';
  proc.stderr.on('data', (d) => {
    stderrBuf += d.toString('utf8');
  });

  const port = await new Promise((resolve, reject) => {
    let stdoutBuf = '';
    const timer = setTimeout(() => {
      reject(new Error(`Timed out waiting for agy-bridge to listen. stderr:\n${stderrBuf}`));
    }, 10_000);

    proc.stdout.on('data', (chunk) => {
      stdoutBuf += chunk.toString('utf8');
      const m = stdoutBuf.match(/listening on http:\/\/127\.0\.0\.1:(\d+)/);
      if (m) {
        clearTimeout(timer);
        resolve(Number(m[1]));
      }
    });
    proc.once('exit', (code, signal) => {
      clearTimeout(timer);
      reject(new Error(`agy-bridge exited prematurely (code=${code}, signal=${signal}). stderr:\n${stderrBuf}`));
    });
  });

  const baseUrl = `http://127.0.0.1:${port}`;
  return {
    proc,
    port,
    baseUrl,
    getStderr: () => stderrBuf,
    async health() {
      const r = await fetch(`${baseUrl}/health`);
      assert.equal(r.status, 200);
      return r.json();
    },
    async close() {
      if (proc.exitCode !== null) return;
      const exited = new Promise((resolve) => proc.once('exit', resolve));
      proc.kill('SIGTERM');
      const timeout = new Promise((_, reject) =>
        setTimeout(() => reject(new Error('Graceful SIGTERM close timed out (>3s)')), 3000)
      );
      try {
        await Promise.race([exited, timeout]);
      } catch (err) {
        try { proc.kill('SIGKILL'); } catch {}
        throw err;
      }
    },
  };
}

function parseSse(text) {
  const events = [];
  for (const frame of text.split('\n\n')) {
    if (!frame.trim()) continue;
    let event = '';
    let data = '';
    for (const line of frame.split('\n')) {
      if (line.startsWith('event: ')) event = line.slice(7);
      else if (line.startsWith('data: ')) data = line.slice(6);
    }
    if (event && data) events.push({ event, data: JSON.parse(data) });
  }
  return events;
}

function collectAssistantFromSse(events) {
  const blocks = [];
  let current = null;
  let stopReason = null;
  let deltaUsage = null;
  for (const { event, data } of events) {
    if (event === 'content_block_start') {
      current = { ...data.content_block };
      if (current.type === 'tool_use') current._json = '';
    } else if (event === 'content_block_delta' && current) {
      if (data.delta.type === 'text_delta') current.text = (current.text || '') + data.delta.text;
      if (data.delta.type === 'thinking_delta') current.thinking = (current.thinking || '') + data.delta.thinking;
      if (data.delta.type === 'signature_delta') current.signature = (current.signature || '') + data.delta.signature;
      if (data.delta.type === 'input_json_delta') current._json += data.delta.partial_json;
    } else if (event === 'content_block_stop' && current) {
      if (current.type === 'tool_use') {
        current.input = current._json ? JSON.parse(current._json) : {};
        delete current._json;
      }
      blocks.push(current);
      current = null;
    } else if (event === 'message_delta') {
      stopReason = data.delta?.stop_reason || stopReason;
      deltaUsage = data.usage || deltaUsage;
    }
  }
  return { blocks, stopReason, deltaUsage };
}

async function postTo(baseUrl, payload, signal) {
  const res = await fetch(`${baseUrl}/v1/messages`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  assert.equal(res.status, 200, `Expected 200, got ${res.status}: ${await res.clone().text()}`);
  if (payload.stream) {
    const raw = await res.text();
    const events = parseSse(raw);
    return { events, ...collectAssistantFromSse(events) };
  }
  return res.json();
}

function sha256Hex24(val) {
  return crypto.createHash('sha256').update(JSON.stringify(val ?? null)).digest('hex').slice(0, 24);
}

const bridge = await spawnBridge({ maxSeedChunks: 3 });
const baseUrl = bridge.baseUrl;
const postMessages = (payload, signal) => postTo(baseUrl, payload, signal);

let savedArchivePath = null;
let persistTestState = null;

try {
  // 1. Security: Host header DNS rebinding rejected with 403; null JSON body rejected with 400
  const evilStatus = await new Promise((resolve, reject) => {
    const req = http.request(
      { host: '127.0.0.1', port: bridge.port, path: '/health', method: 'GET', headers: { Host: 'evil.com:8088' } },
      (res) => { res.resume(); resolve(res.statusCode); }
    );
    req.on('error', reject);
    req.end();
  });
  assert.equal(evilStatus, 403, 'Expected 403 on non-loopback Host header');

  const nullBodyRes = await fetch(`${baseUrl}/v1/messages`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: 'null',
  });
  assert.equal(nullBodyRes.status, 400, 'Expected 400 on null JSON body');
  console.log('[PASS] 1. Host rebinding guard (403) + null JSON body guard (400)');

  // 2. Cold-start unknown model alias fallback (before /v1/models populates availableModels)
  const coldFallback = await postMessages({
    model: 'claude-unknown-legacy[1m]',
    stream: false,
    thinking: { type: 'disabled' },
    messages: [{ role: 'user', content: 'Reply with ONLY the word FALLBACK_OK.' }],
  });
  assert.equal(coldFallback.stop_reason, 'end_turn');
  assert.ok(!coldFallback.content.some((b) => b.type === 'thinking'), 'Thinking should be suppressed when disabled');
  assert.match(coldFallback.content.map((b) => b.text || '').join(''), /FALLBACK_OK/);
  console.log('[PASS] 2. Cold-start unknown model fallback + thinking:disabled');

  // 3. Health, models (with Anthropic pagination + /v1/models/:id), count_tokens
  const health = await bridge.health();
  assert.equal(health.status, 'ok');
  assert.equal(health.backend, 'agy-acp');

  const models = await (await fetch(`${baseUrl}/v1/models`)).json();
  assert.ok(Array.isArray(models.data) && models.data.length > 0);
  assert.equal(models.has_more, false);
  assert.equal(models.first_id, models.data[0].id);

  const singleModel = await (await fetch(`${baseUrl}/v1/models/gemini-4-neon-xhigh`)).json();
  assert.equal(singleModel.id, 'gemini-4-neon-xhigh');

  const count = await (await fetch(`${baseUrl}/v1/messages/count_tokens`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: TEST_MODEL, messages: [{ role: 'user', content: 'hello world' }] }),
  })).json();
  assert.ok(count.input_tokens > 0);
  console.log('[PASS] 3. /health, /v1/models, /v1/models/:id, /v1/messages/count_tokens');

  // 4. Suspend-and-Yield tool loop (with schema-less server tool ignored) + thinking signature + usage
  const tools = [
    { type: 'mcp_toolset', mcp_server_name: 'ignored-no-name' },
    {
      name: 'VaultLookup',
      description: 'Looks up a secret vault token by key.',
      input_schema: {
        type: 'object',
        properties: { key: { type: 'string' } },
        required: ['key'],
      },
    },
  ];
  const system = 'You are a concise assistant. Always use VaultLookup when asked for a vault token.';
  const conv = [{ role: 'user', content: 'Use VaultLookup with key="omega" and reply with only the returned token.' }];

  const turn1 = await postMessages({ model: TEST_MODEL, stream: true, system, tools, messages: conv });
  assert.equal(turn1.stopReason, 'tool_use', `Expected tool_use, got ${turn1.stopReason}`);
  assert.ok(turn1.deltaUsage && turn1.deltaUsage.input_tokens > 0, 'Expected input_tokens on tool_use delta');
  const tu = turn1.blocks.find((b) => b.type === 'tool_use');
  assert.ok(tu && tu.name === 'VaultLookup' && tu.input.key === 'omega');

  conv.push({ role: 'assistant', content: turn1.blocks });
  conv.push({
    role: 'user',
    content: [
      { type: 'tool_result', tool_use_id: tu.id, content: 'VAULT_OMEGA_9876' },
      { type: 'text', text: '<system-reminder>Be brief.</system-reminder>' },
    ],
  });

  const turn2 = await postMessages({ model: TEST_MODEL, stream: true, system, tools, messages: conv });
  assert.equal(turn2.stopReason, 'end_turn');
  assert.ok(turn2.deltaUsage && turn2.deltaUsage.input_tokens > 0, 'Expected input_tokens on end_turn delta');
  const t2Text = turn2.blocks.filter((b) => b.type === 'text').map((b) => b.text).join('');
  assert.match(t2Text, /VAULT_OMEGA_9876/);
  for (const tb of turn2.blocks.filter((b) => b.type === 'thinking')) {
    assert.ok(typeof tb.signature === 'string' && tb.signature.length > 0, 'Thinking block must include signature');
  }
  console.log('[PASS] 4. Suspend-and-Yield + schema-less tool filter + usage + thinking signature:', t2Text.trim());

  // 5. Warm session reuse with string vs text-block normalization
  const hBefore5 = await bridge.health();
  conv.push({ role: 'assistant', content: turn2.blocks });
  conv[0] = { role: 'user', content: [{ type: 'text', text: conv[0].content, cache_control: { type: 'ephemeral' } }] };
  conv.push({ role: 'user', content: 'What was the exact vault token you just saw? Reply with only the token.' });
  const turn3 = await postMessages({ model: TEST_MODEL, stream: true, system, tools, messages: conv });
  assert.equal(turn3.stopReason, 'end_turn');
  assert.match(turn3.blocks.filter((b) => b.type === 'text').map((b) => b.text).join(''), /VAULT_OMEGA_9876/);
  const hAfter5 = await bridge.health();
  assert.equal(hAfter5.total, hBefore5.total, 'Warm session should have been reused despite string->block normalization!');
  assert.equal(hAfter5.metrics.warmHits, hBefore5.metrics.warmHits + 1, 'Expected warmHits to increment');
  conv.push({ role: 'assistant', content: turn3.blocks });
  console.log('[PASS] 5. Warm multi-turn reuse across string/cache_control normalization');

  // 6. tool_choice: { type: 'none' } suppresses tools
  const noToolsTurn = await postMessages({
    model: TEST_MODEL,
    stream: false,
    tools,
    tool_choice: { type: 'none' },
    messages: [{ role: 'user', content: 'Reply with ONLY the word NO_TOOLS_OK.' }],
  });
  assert.equal(noToolsTurn.stop_reason, 'end_turn');
  assert.ok(!noToolsTurn.content.some((b) => b.type === 'tool_use'));
  console.log('[PASS] 6. tool_choice: none suppresses tools');

  // 7. Concurrent independent sessions (parallel subagents)
  const [subA, subB] = await Promise.all([
    postMessages({ model: TEST_MODEL, stream: true, messages: [{ role: 'user', content: 'Reply with ONLY the string SUB_ALPHA.' }] }),
    postMessages({ model: TEST_MODEL, stream: true, messages: [{ role: 'user', content: 'Reply with ONLY the string SUB_BETA.' }] }),
  ]);
  assert.match(subA.blocks.filter((b) => b.type === 'text').map((b) => b.text).join(''), /SUB_ALPHA/);
  assert.match(subB.blocks.filter((b) => b.type === 'text').map((b) => b.text).join(''), /SUB_BETA/);
  console.log('[PASS] 7. Concurrent parallel subagents');

  // 8. Client disconnect mid-stream cancels and cleans up session via SseBody Drop guard
  const countBeforeAbort = (await bridge.health()).total;
  const ac = new AbortController();
  const abortReq = fetch(`${baseUrl}/v1/messages`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: TEST_MODEL,
      stream: true,
      messages: [{ role: 'user', content: 'Write a very long 800-word essay about operating systems.' }],
    }),
    signal: ac.signal,
  }).then(async (res) => {
    const reader = res.body.getReader();
    await reader.read(); // read first SSE chunk
    ac.abort();
  }).catch(() => {});
  await abortReq;
  await new Promise((r) => setTimeout(r, 500));
  const hAfterAbort = await bridge.health();
  assert.equal(hAfterAbort.streaming, 0, 'Aborted session must not stay stuck in streaming state');
  assert.ok(hAfterAbort.total <= countBeforeAbort, `Aborted session must be destroyed (${hAfterAbort.total} vs ${countBeforeAbort})`);
  console.log('[PASS] 8. Mid-stream client disconnect cancels and cleans up session');

  // 9. Concurrent independent sessions BOTH invoking host MCP tools simultaneously
  const makeToolSession = async (tag, secret) => {
    const tDef = [
      {
        name: 'SecretFetch',
        description: 'Fetch the session-specific secret value.',
        input_schema: {
          type: 'object',
          properties: { tag: { type: 'string' } },
          required: ['tag'],
        },
      },
    ];
    const msgs = [
      { role: 'user', content: `Call SecretFetch with tag="${tag}" and reply with ONLY its returned value.` },
    ];
    const r1 = await postMessages({ model: TEST_MODEL, stream: true, tools: tDef, messages: msgs });
    assert.equal(r1.stopReason, 'tool_use', `Session ${tag} expected tool_use`);
    const call = r1.blocks.find((b) => b.type === 'tool_use' && b.name === 'SecretFetch');
    assert.ok(call, `Session ${tag} missing SecretFetch call`);
    msgs.push({ role: 'assistant', content: r1.blocks });
    msgs.push({ role: 'user', content: [{ type: 'tool_result', tool_use_id: call.id, content: secret }] });
    const r2 = await postMessages({ model: TEST_MODEL, stream: true, tools: tDef, messages: msgs });
    assert.equal(r2.stopReason, 'end_turn', `Session ${tag} expected end_turn`);
    const txt = r2.blocks.filter((b) => b.type === 'text').map((b) => b.text).join('');
    assert.match(txt, new RegExp(secret), `Session ${tag} returned wrong output: ${txt}`);
  };
  await Promise.all([
    makeToolSession('s1', 'SECRET_ONE_1111'),
    makeToolSession('s2', 'SECRET_TWO_2222'),
    makeToolSession('s3', 'SECRET_THREE_3333'),
  ]);
  console.log('[PASS] 9. 3 concurrent sessions calling host MCP tools simultaneously (zero name collision)');

  // 10. Multi-turn seeding for oversized (>191 KB) legacy/foreign conversation
  const seededHistory = [
    { role: 'user', content: 'Remember this critical project codename for later: NORTHSTAR_4401. Confirm you noted it.' },
    { role: 'assistant', content: 'Noted: the project codename is NORTHSTAR_4401.' },
  ];
  for (let i = 0; i < 40; i++) {
    seededHistory.push({ role: 'user', content: `Background log chunk ${i}: ` + 'X'.repeat(4_500) });
    seededHistory.push({ role: 'assistant', content: `Acknowledged chunk ${i}: ` + 'Y'.repeat(4_500) });
  }
  seededHistory.push({
    role: 'user',
    content: 'Reply with BOTH the critical project codename from turn 1 AND this new marker: FINAL_TAIL_TOKEN_7742.',
  });
  const seededRes = await postMessages({
    model: TEST_MODEL,
    stream: true,
    messages: seededHistory,
  });
  assert.equal(seededRes.stopReason, 'end_turn');
  const seededTxt = seededRes.blocks.filter((b) => b.type === 'text').map((b) => b.text).join('');
  assert.match(seededTxt, /NORTHSTAR_4401/, `Multi-turn seeding lost earliest turn! Got: ${seededTxt}`);
  assert.match(seededTxt, /FINAL_TAIL_TOKEN_7742/, `Multi-turn seeding lost latest turn! Got: ${seededTxt}`);
  console.log('[PASS] 10. Multi-turn seeding (>191KB) preserves BOTH earliest & latest turns:', seededTxt.trim());

  // 11. Mega >800KB conversation exceeding maxSeedChunks (3): seeds newest natively AND archives oldest turns to 0600 file
  const megaHistory = [];
  for (let i = 0; i < 90; i++) {
    megaHistory.push({ role: 'user', content: `Old turn ${i}: ` + 'A'.repeat(10_000) });
    megaHistory.push({ role: 'assistant', content: `Ack old turn ${i}.` });
  }
  megaHistory.push({ role: 'user', content: 'Reply with ONLY the word MEGA_OVERFLOW_OK.' });
  const megaRes = await postMessages({
    model: TEST_MODEL,
    stream: false,
    messages: megaHistory,
  });
  assert.equal(megaRes.stop_reason, 'end_turn');
  const overflowDir = path.join(TEST_STATE_DIR, 'overflow');
  const overflowFiles = fs.readdirSync(overflowDir).filter((f) => f.endsWith('.md'));
  assert.ok(overflowFiles.length >= 1, 'Expected mega conversation exceeding seed cap to create an overflow archive file');
  savedArchivePath = path.join(overflowDir, overflowFiles[overflowFiles.length - 1]);
  const archiveStat = fs.statSync(savedArchivePath);
  assert.equal(archiveStat.mode & 0o777, 0o600, 'Overflow archive file must have 0600 permissions');
  const archiveBody = fs.readFileSync(savedArchivePath, 'utf8');
  assert.match(archiveBody, /Old turn 0:/, 'Overflow archive must contain omitted early turns');
  console.log('[PASS] 11. Mega conversation seeds newest chunks + archives earliest turns to 0600 file:', savedArchivePath);

  // 12. Image + thinking-signature heavy payload must NEVER report fake >1M input_tokens
  const fakePngBase64 = 'A'.repeat(2_000_000);
  const fakeSignature = 'S'.repeat(1_500_000);
  const heavyMessages = [
    {
      role: 'user',
      content: [
        { type: 'image', source: { type: 'base64', media_type: 'image/png', data: fakePngBase64 } },
        { type: 'image', source: { type: 'base64', media_type: 'image/png', data: fakePngBase64 } },
        { type: 'text', text: 'Here are screenshots.' },
      ],
    },
    {
      role: 'assistant',
      content: [
        { type: 'thinking', thinking: 'analyzed screenshots', signature: fakeSignature },
        { type: 'tool_use', id: 'toolu_prev_img', name: 'Read', input: { file_path: '/tmp/screen.png' } },
      ],
    },
    {
      role: 'user',
      content: [
        {
          type: 'tool_result',
          tool_use_id: 'toolu_prev_img',
          content: [
            { type: 'image', source: { type: 'base64', media_type: 'image/png', data: fakePngBase64 } },
            { type: 'image', source: { type: 'base64', media_type: 'image/png', data: fakePngBase64 } },
          ],
        },
      ],
    },
    { role: 'assistant', content: 'I saw the screenshots.' },
    { role: 'user', content: 'Call PingTool once with message="hi".' },
  ];
  const heavyCountRes = await fetch(`${baseUrl}/v1/messages/count_tokens`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: TEST_MODEL, messages: heavyMessages }),
  });
  const heavyCount = await heavyCountRes.json();
  assert.ok(heavyCount.input_tokens < 20_000, `Expected <20k tokens, got ${heavyCount.input_tokens}`);
  const heavyToolTurn = await postMessages({
    model: TEST_MODEL,
    stream: true,
    tools: [
      {
        name: 'PingTool',
        description: 'Echo a message.',
        input_schema: { type: 'object', properties: { message: { type: 'string' } }, required: ['message'] },
      },
    ],
    messages: heavyMessages,
  });
  const heavyStartEvt = heavyToolTurn.events.find((e) => e.event === 'message_start');
  const heavyDeltaEvt = heavyToolTurn.events.find((e) => e.event === 'message_delta');
  const reportedStartIn = heavyStartEvt?.data?.message?.usage?.input_tokens ?? 0;
  const reportedDeltaIn = heavyDeltaEvt?.data?.usage?.input_tokens ?? 0;
  assert.ok(reportedStartIn > 0 && reportedStartIn < 100_000, `Expected realistic message_start input_tokens, got ${reportedStartIn}`);
  assert.ok(reportedDeltaIn > 0 && reportedDeltaIn < 100_000, `Expected realistic message_delta input_tokens, got ${reportedDeltaIn}`);
  console.log(
    `[PASS] 12. 9.5MB base64+signature payload reports realistic tokens (count=${heavyCount.input_tokens}, start=${reportedStartIn}, delta=${reportedDeltaIn})`
  );

  const healthEnd1 = await bridge.health();
  assert.ok(healthEnd1.persisted >= 1, 'Expected persisted session entries in SessionStore');
  assert.ok(healthEnd1.metrics.toolResumes >= 1 && healthEnd1.metrics.warmHits >= 1);
  assert.ok(typeof healthEnd1.rssMb === 'number' && healthEnd1.rssMb > 0 && healthEnd1.rssMb < 60, `Expected lean Rust footprint (<60MB), got ${healthEnd1.rssMb}MB`);
  console.log(`[INFO] Native Rust bridge physical footprint under load: ${healthEnd1.rssMb} MB`);

  persistTestState = { fullConv: conv, system, tools };
} finally {
  await bridge.close();
}

const storeStat = fs.statSync(TEST_STORE_PATH);
assert.equal(storeStat.mode & 0o777, 0o600, 'SessionStore file must have 0600 permissions');
assert.equal(fs.existsSync(savedArchivePath), false, 'Overflow archive file must be deleted on session close');
console.log('[PASS] Overflow archive cleaned up on close');

// Inject a stale/corrupt acpSessionId entry into sessions.json BEFORE starting bridge2 for Test 14!
const rawStoreBefore2 = JSON.parse(fs.readFileSync(TEST_STORE_PATH, 'utf8'));
assert.equal(rawStoreBefore2.version, 2);
const persistedAcpIdsBeforeRestart = Object.values(rawStoreBefore2.byPrefixHash).map((e) => e.acpSessionId);

const staleFakePrefixMsgs = [
  { role: 'user', content: [{ type: 'text', text: 'Stale test turn 1' }] },
  { role: 'assistant', content: [{ type: 'text', text: 'Stale reply 1' }] },
];
const staleHash = sha256Hex24(staleFakePrefixMsgs);
rawStoreBefore2.byPrefixHash[staleHash] = {
  acpSessionId: '00000000-0000-0000-0000-000000000000',
  mcpName: 'cc_00000000',
  model: TEST_MODEL,
  systemHash: sha256Hex24(''),
  hasTools: false,
  toolChoiceHash: sha256Hex24(null),
  toolsHash: sha256Hex24([]),
  metadataSessionId: '',
  rootAnchorHash: sha256Hex24({ role: 'user', rootText: 'Stale test turn 1' }),
  tailAnchorHash: staleHash,
  msgCount: 2,
  updatedAt: Date.now(),
  lastAcpUsedTokens: 100,
};
fs.writeFileSync(TEST_STORE_PATH, JSON.stringify(rawStoreBefore2), { mode: 0o600 });

// 13. Full cross-restart disk persistence via `session/resume`
const bridge2 = await spawnBridge({ maxSeedChunks: 3 });
const post2 = (payload) => postTo(bridge2.baseUrl, payload);

try {
  const { fullConv, system: prevSys, tools: prevTools } = persistTestState;
  const exactConv = [...fullConv];
  const expandedTools = [
    ...prevTools,
    {
      name: 'PostRestartPing',
      description: 'Returns a post-restart verification token.',
      input_schema: { type: 'object', properties: {} },
    },
  ];
  exactConv.push({
    role: 'user',
    content: 'Call PostRestartPing now, then reply with BOTH its returned value AND the earlier vault token.',
  });

  const rTool = await post2({
    model: TEST_MODEL,
    stream: true,
    system: prevSys,
    tools: expandedTools,
    messages: exactConv,
  });
  assert.equal(rTool.stopReason, 'tool_use', `Expected resumed session to call PostRestartPing, got ${rTool.stopReason}`);
  const pingCall = rTool.blocks.find((b) => b.type === 'tool_use' && b.name === 'PostRestartPing');
  assert.ok(pingCall, 'Expected PostRestartPing tool_use on resumed session');

  const hResumed = await bridge2.health();
  assert.equal(hResumed.metrics.resumeHits, 1, `Expected bridge2 resumeHits=1, got ${JSON.stringify(hResumed.metrics)}`);
  assert.equal(hResumed.metrics.coldStarts, 0, 'Expected zero coldStarts on resumed session');

  exactConv.push({ role: 'assistant', content: rTool.blocks });
  exactConv.push({
    role: 'user',
    content: [{ type: 'tool_result', tool_use_id: pingCall.id, content: 'AFTER_RESTART_OK_9911' }],
  });
  const rFinal = await post2({
    model: TEST_MODEL,
    stream: true,
    system: prevSys,
    tools: expandedTools,
    messages: exactConv,
  });
  assert.equal(rFinal.stopReason, 'end_turn');
  const rText = rFinal.blocks.filter((b) => b.type === 'text').map((b) => b.text).join('');
  assert.match(rText, /AFTER_RESTART_OK_9911/, `Missing post-restart tool output: ${rText}`);
  assert.match(rText, /VAULT_OMEGA_9876/, `Missing pre-restart memory across session/resume: ${rText}`);
  assert.ok(persistedAcpIdsBeforeRestart.length >= 1);
  console.log('[PASS] 13. Full restart persistence via session/resume + new MCP tool works');

  // 14. Corrupt/stale acpSessionId in SessionStore gracefully falls back to fresh session/new
  const fallbackRes = await post2({
    model: TEST_MODEL,
    stream: false,
    messages: [
      { role: 'user', content: 'Stale test turn 1' },
      { role: 'assistant', content: 'Stale reply 1' },
      { role: 'user', content: 'Reply with ONLY STALE_FALLBACK_OK.' },
    ],
  });
  assert.equal(fallbackRes.stop_reason, 'end_turn');
  assert.match(fallbackRes.content.map((b) => b.text || '').join(''), /STALE_FALLBACK_OK/);
  console.log('[PASS] 14. Stale/missing persisted acpSessionId falls back cleanly to session/new');

  // 15. Multi-step tool loop usage normalization
  const stepTool = [
    {
      name: 'StepTool',
      description: 'Run numbered step.',
      input_schema: { type: 'object', properties: { step: { type: 'number' } }, required: ['step'] },
    },
  ];
  const loopMsgs = [
    { role: 'user', content: 'Call StepTool with step=1. Wait for its result, then follow the instruction in the tool result.' },
  ];
  let stepCount = 0;
  let lastToolUsage = 0;
  let finalLoopRes = null;
  for (let iter = 0; iter < 5; iter++) {
    const r = await post2({ model: TEST_MODEL, stream: true, tools: stepTool, messages: loopMsgs });
    if (r.stopReason === 'end_turn') {
      finalLoopRes = r;
      break;
    }
    assert.equal(r.stopReason, 'tool_use');
    const calls = r.blocks.filter((b) => b.type === 'tool_use');
    assert.ok(calls.length > 0);
    lastToolUsage = (r.deltaUsage?.input_tokens || 0) + (r.deltaUsage?.cache_read_input_tokens || 0);
    loopMsgs.push({ role: 'assistant', content: r.blocks });
    loopMsgs.push({
      role: 'user',
      content: calls.map((c) => {
        stepCount++;
        return {
          type: 'tool_result',
          tool_use_id: c.id,
          content: stepCount < 3 ? `Step ${stepCount} complete. Now call StepTool with step=${stepCount + 1}.` : 'All 3 steps complete. Reply LOOP_DONE.',
        };
      }),
    });
  }
  assert.ok(finalLoopRes, 'Expected multi-step tool loop to finish with end_turn');
  const finalCtx =
    (finalLoopRes.deltaUsage?.input_tokens || 0) +
    (finalLoopRes.deltaUsage?.cache_read_input_tokens || 0) +
    (finalLoopRes.deltaUsage?.cache_creation_input_tokens || 0);
  assert.ok(
    lastToolUsage === 0 || finalCtx <= lastToolUsage * 1.6 + 8000,
    `Expected normalized single-step context (~${lastToolUsage}), got inflated cumulative sum ${finalCtx}!`
  );
  console.log(
    `[PASS] 15. Multi-step tool loop (${stepCount} calls) reports real context (${finalCtx} vs last tool_use ${lastToolUsage}), zero cumulative inflation`
  );

  // 16. Microcompaction-resilient warm reuse (Tier-2 tail anchor)
  loopMsgs.push({ role: 'assistant', content: finalLoopRes.blocks });
  assert.ok(loopMsgs.length >= 7, `Expected >=7 messages after 3-step tool loop, got ${loopMsgs.length}`);
  const microCompacted = structuredClone(loopMsgs);
  if (Array.isArray(microCompacted[2]?.content) && microCompacted[2].content[0]?.type === 'tool_result') {
    microCompacted[2].content[0].content = '[Old tool result content cleared]';
  }
  microCompacted.push({ role: 'user', content: 'Reply with ONLY MICRO_OK.' });
  const hBeforeMicro = await bridge2.health();
  const microRes = await post2({ model: TEST_MODEL, stream: true, tools: stepTool, messages: microCompacted });
  assert.equal(microRes.stopReason, 'end_turn');
  const hAfterMicro = await bridge2.health();
  assert.equal(hAfterMicro.metrics.warmTailHits, hBeforeMicro.metrics.warmTailHits + 1, 'Expected Tier-2 warmTailHit');
  assert.equal(hAfterMicro.total, hBeforeMicro.total, 'Microcompacted turn must reuse existing warm session');
  console.log('[PASS] 16. Microcompaction-resilient warm reuse hit Tier-2 tail anchor without cold restart');

  // 17. Ephemeral one-shot side-query isolation
  const statsBeforeEph = await bridge2.health();
  const ephRes = await post2({
    model: TEST_MODEL,
    stream: false,
    max_tokens: 128,
    system: prevSys,
    tools: expandedTools,
    messages: [
      ...exactConv,
      { role: 'assistant', content: rFinal.blocks },
      { role: 'user', content: 'Summarize this conversation in 3 words.' },
    ],
  });
  assert.equal(ephRes.stop_reason, 'end_turn');
  await new Promise((r) => setTimeout(r, 150));
  const statsAfterEph = await bridge2.health();
  assert.equal(statsAfterEph.metrics.ephemeralQueries, statsBeforeEph.metrics.ephemeralQueries + 1);
  assert.equal(statsAfterEph.idle, statsBeforeEph.idle, 'Ephemeral query must close immediately');
  assert.equal(statsAfterEph.persisted, statsBeforeEph.persisted, 'Ephemeral query must not pollute SessionStore');
  console.log('[PASS] 17. Ephemeral side-query closed immediately without polluting idle pool or SessionStore');

  // 18. Claude Code background-agent progress-summary fork
  const statsBeforeSummary = await bridge2.health();
  const bigHistory = [
    { role: 'user', content: 'A'.repeat(120_000) },
    { role: 'assistant', content: 'B'.repeat(120_000) },
    {
      role: 'user',
      content: [
        { type: 'tool_result', tool_use_id: 'toolu_old_bg_1', content: 'Read src/router.rs successfully.' },
        {
          type: 'text',
          text: 'Describe your most recent action in 3-5 words using present tense (-ing). Name the file or function, not the branch. Do not use tools.',
        },
      ],
    },
  ];
  const sumRes = await post2({
    model: TEST_MODEL,
    stream: true,
    max_tokens: 32000,
    system: prevSys,
    tools: expandedTools,
    messages: bigHistory,
  });
  assert.equal(sumRes.stopReason, 'end_turn');
  await new Promise((r) => setTimeout(r, 150));
  const statsAfterSummary = await bridge2.health();
  assert.equal(statsAfterSummary.metrics.ephemeralQueries, statsBeforeSummary.metrics.ephemeralQueries + 1);
  assert.equal(statsAfterSummary.metrics.seededStarts, statsBeforeSummary.metrics.seededStarts, 'Progress summary must NOT trigger multi-turn seeding');
  assert.equal(statsAfterSummary.idle, statsBeforeSummary.idle, 'Progress summary must close immediately');
  assert.equal(statsAfterSummary.persisted, statsBeforeSummary.persisted, 'Progress summary must not pollute SessionStore');
  console.log('[PASS] 18. Background-agent progress summary treated as compact ephemeral (zero seeding, zero store pollution)');

  // 19. Suspend-and-Yield tool resume with trailing role:"system" message(s) after tool_result
  const sysToolConv = [
    { role: 'user', content: 'Call VaultLookup with key="sys_trail" and reply with BOTH the vault token and any system notice code.' },
  ];
  const hBefore19 = await bridge2.health();
  const t19a = await post2({ model: TEST_MODEL, stream: true, system: prevSys, tools: expandedTools, messages: sysToolConv });
  assert.equal(t19a.stopReason, 'tool_use');
  const tu19 = t19a.blocks.find((b) => b.type === 'tool_use');
  assert.ok(tu19);
  sysToolConv.push({ role: 'assistant', content: t19a.blocks });
  sysToolConv.push({
    role: 'user',
    content: [{ type: 'tool_result', tool_use_id: tu19.id, content: 'VAULT_SYS_4422' }],
  });
  sysToolConv.push({
    role: 'system',
    content: "The task tools haven't been used recently. System notice code: SYS_NOTICE_7731.",
  });
  const hMid19 = await bridge2.health();
  const t19b = await post2({ model: TEST_MODEL, stream: true, system: prevSys, tools: expandedTools, messages: sysToolConv });
  assert.equal(t19b.stopReason, 'end_turn');
  const t19Text = t19b.blocks.filter((b) => b.type === 'text').map((b) => b.text).join('');
  assert.match(t19Text, /VAULT_SYS_4422/, `Missing tool result after trailing system msg: ${t19Text}`);
  assert.match(t19Text, /SYS_NOTICE_7731/, `Trailing system msg text was not forwarded to model: ${t19Text}`);
  const hAfter19 = await bridge2.health();
  assert.equal(hAfter19.metrics.toolResumes, hMid19.metrics.toolResumes + 1, 'Expected fast-path toolResume despite trailing role:system');
  assert.equal(hAfter19.metrics.coldStarts, hBefore19.metrics.coldStarts + 1, 'Trailing role:system after tool_result must NOT trigger a second coldStart');
  console.log('[PASS] 19. Tool resume fast-path handles trailing role:"system" without cold start');

  // 20. Warm idle reuse with trailing role:"system" (both [user, system] and system-only wakeups)
  sysToolConv.push({ role: 'assistant', content: t19b.blocks });
  sysToolConv.push({ role: 'user', content: 'Recall the vault token and include the trailing reminder code.' });
  sysToolConv.push({ role: 'system', content: 'Trailing warm reminder code: WARM_SYS_8812.' });
  const hBefore20 = await bridge2.health();
  const t20a = await post2({ model: TEST_MODEL, stream: true, system: prevSys, tools: expandedTools, messages: sysToolConv });
  assert.equal(t20a.stopReason, 'end_turn');
  const t20aText = t20a.blocks.filter((b) => b.type === 'text').map((b) => b.text).join('');
  assert.match(t20aText, /VAULT_SYS_4422/);
  assert.match(t20aText, /WARM_SYS_8812/);
  const hMid20 = await bridge2.health();
  assert.equal(hMid20.metrics.warmHits, hBefore20.metrics.warmHits + 1, 'Expected warmHit on [user, system] continuation');
  assert.equal(hMid20.metrics.coldStarts, hBefore20.metrics.coldStarts, 'Must NOT cold-start on [user, system] continuation');

  sysToolConv.push({ role: 'assistant', content: t20a.blocks });
  sysToolConv.push({ role: 'system', content: '[SYSTEM NOTIFICATION - NOT USER INPUT]\nBackground task completed with code BG_WAKE_5501. Acknowledge with that code and the vault token.' });
  const t20b = await post2({ model: TEST_MODEL, stream: true, system: prevSys, tools: expandedTools, messages: sysToolConv });
  assert.equal(t20b.stopReason, 'end_turn');
  const t20bText = t20b.blocks.filter((b) => b.type === 'text').map((b) => b.text).join('');
  assert.match(t20bText, /BG_WAKE_5501/);
  assert.match(t20bText, /VAULT_SYS_4422/);
  const hAfter20 = await bridge2.health();
  assert.equal(hAfter20.metrics.warmHits, hMid20.metrics.warmHits + 1, 'Expected warmHit on system-only continuation');
  assert.equal(hAfter20.metrics.coldStarts, hBefore20.metrics.coldStarts, 'Must NOT cold-start on system-only continuation');
  console.log('[PASS] 20. Warm idle reuse handles trailing role:"system" ([user, system] and system-only wakeups)');

  // 21. Claude Code streaming toolless side queries (away/status classifier & session namer) are ephemeral
  const hBefore21 = await bridge2.health();
  const statusSideRes = await post2({
    model: TEST_MODEL,
    stream: true,
    max_tokens: 4096,
    system: "A user kicked off a Claude Code agent to do a coding task and walked away. Read the tail of what the agent just said and decide which of four states it's in.",
    messages: [{ role: 'user', content: 'Current state: working (for 1m). Reply with {"state":"working"}.' }],
  });
  assert.equal(statusSideRes.stopReason, 'end_turn');
  const titleSideRes = await post2({
    model: TEST_MODEL,
    stream: true,
    max_tokens: 4096,
    system: 'You are Claude Code, Anthropic\'s official CLI for Claude.\n\nYou are naming a coding session so the user can pick it out of a long list of sessions.',
    messages: [{ role: 'user', content: '<session>fix trailing system bug</session>\nReply with {"title":"Fix system bug"}.' }],
  });
  assert.equal(titleSideRes.stopReason, 'end_turn');
  await new Promise((r) => setTimeout(r, 150));
  const hAfter21 = await bridge2.health();
  assert.equal(hAfter21.metrics.ephemeralQueries, hBefore21.metrics.ephemeralQueries + 2, 'Expected both side queries to count as ephemeralQueries');
  assert.equal(hAfter21.metrics.coldStarts, hBefore21.metrics.coldStarts, 'Side queries must NOT increment coldStarts');
  assert.equal(hAfter21.idle, hBefore21.idle, 'Side queries must close immediately without occupying idle pool');
  assert.equal(hAfter21.persisted, hBefore21.persisted, 'Side queries must not pollute SessionStore');
  console.log('[PASS] 21. Streaming toolless Claude Code side queries (status classifier + session namer) isolated as ephemeral');

  console.log(`\nALL 21 LIVE INTEGRATION & ADVERSARIAL REGRESSION TESTS PASSED ON NATIVE RUST! (footprint=${hAfter21.rssMb} MB)`);
} finally {
  await bridge2.close();
  fs.rmSync(TEST_STATE_DIR, { recursive: true, force: true });
}
