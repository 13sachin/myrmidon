import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, readdirSync, existsSync, rmSync } from "node:fs";
import { syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import net from "node:net";
import test from "node:test";

// the person's channel the session's server holds: one fake socket for the file, answering
// each test's views from that test's state; the secret on a descriptor read at load
const personDir = mkdtempSync(join(tmpdir(), "person-"));
let answerPerson = () => ({ ok: false });
const personServer = net.createServer((conn) => {
  let text = "";
  conn.on("data", (chunk) => {
    text += chunk;
    if (text.includes("\n")) conn.end(JSON.stringify(answerPerson(JSON.parse(text))) + "\n");
  });
});
await new Promise((resolve) => personServer.listen(0, "127.0.0.1", resolve));
personServer.unref();
writeFileSync(join(personDir, "secret"), "the-session-secret");
process.env.MYRMIDON_PERSON_FD = String(fs.openSync(join(personDir, "secret"), "r"));
process.env.MYRMIDON_PERSON_PORT = String(personServer.address().port);

async function setup(t) {
  const root = mkdtempSync(join(tmpdir(), "study-client-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  mkdirSync(join(root, ".pi"));
  writeFileSync(join(root, ".pi", "mcp.json"), JSON.stringify({
    mcpServers: { myrmidon: { command: "harness", args: ["serve", "--delivery-limit", "20480",
      "--delivery-unit", "bytes"] } },
  }));
  const calls = [];
  let state = `study: built\nparsed:\n  workspace  ${root}`;
  answerPerson = (request) => {
    assert.equal(request.secret, "the-session-secret");
    calls.push(request.argv);
    return { ok: true, status: 0, stdout: request.argv.includes("open") ? state : "{}", stderr: "" };
  };
  t.after(() => { t.mock.restoreAll(); syncBuiltinESMExports(); });
  const { default: register } = await import("../../src/myrmidon/server/clients/pi/extensions/myrmidon.ts");
  const hooks = new Map();
  const sessionEntries = [];
  const load = () => register({
    on: (name, handler) => hooks.set(name, handler),
    appendEntry: (customType, data) => sessionEntries.push({ type: "custom", customType, data }),
    registerCommand() {}, registerProvider() {}, sendMessage() {},
  });
  load();
  const ctx = { cwd: root, hasUI: false,
    sessionManager: { getBranch: () => sessionEntries } };
  await hooks.get("session_start")({}, ctx);
  const emit = (name, event = {}) => hooks.get(name)(event, ctx);
  const resume = () => emit("before_agent_start", { messageType: "user" });
  const reload = async () => { load(); await emit("session_start"); await resume(); };
  const captures = () => readdirSync(join(root, "observations"))
    .filter((name) => name.startsWith("delivery-pi-"))
    .map((name) => JSON.parse(readFileSync(join(root, "observations", name), "utf8")));
  return { root, calls, hooks, ctx, sessionEntries, emit, resume, reload, captures,
    setState: (value) => { state = value; } };
}

async function seedEvidence(env) {
  await env.resume();
  const full = { ok: true, findings: [{ id: "UNREAD_ROW", message: "row unavailable" }],
    inputs: [{ path: "system.itp", sha256: "a".repeat(64) }] };
  mkdirSync(join(env.root, "observations"), { recursive: true });
  const bytes = JSON.stringify(full);
  writeFileSync(join(env.root, "observations", "full.json"), bytes);
  const evidence = { ...full, detail: { path: "observations/full.json",
    sha256: createHash("sha256").update(bytes).digest("hex"), source_event: "ev-read", omitted_fields: [] } };
  const checked = { toolName: "mcp__myrmidon__file_check", input: { path: "system.itp" },
    toolCallId: "initial-check", isError: false, content: [], structuredContent: evidence };
  await env.emit("tool_result", checked);
  return { evidence, checked };
}

const context = (env) => env.emit("context", { messages: [] });
const includesFinding = async (env) => JSON.stringify(await context(env)).includes("UNREAD_ROW");

test("Pi reconciles each user turn, including resume", async (t) => {
  const env = await setup(t);
  env.setState("RUNNING observed at T1");
  assert.ok((await env.resume()).message.content.includes("RUNNING observed at T1"));
  assert.equal(await env.emit("before_agent_start", { messageType: "custom" }), undefined);
  env.setState("COMPLETED not collected observed at T2");
  assert.ok((await env.resume()).message.content.includes("COMPLETED not collected observed at T2"));
  assert.equal(env.calls.filter((args) => args.includes("open")).length, 2);
  assert.deepEqual(env.calls.find((args) => args.includes("open")), ["study", "open"]);
});

test("Pi abbreviates only unchanged available position evidence", async (t) => {
  const env = await setup(t);
  const detail = 'study_position: {"source_event":"ev-build","files":["system.gro"]}';
  writeFileSync(join(env.root, "STATUS.md"), "full recorded evidence");
  let state = `study: built\nfreshness: T3\n${detail}\nparsed:\n  workspace  ${env.root}`;
  env.setState(state);
  assert.ok((await env.resume()).message.content.includes(detail));
  state = state.replace("T3", "T4 failed refresh");
  env.setState(state);
  const repeated = (await env.resume()).message.content;
  assert.ok(!repeated.includes(detail));
  assert.ok(repeated.includes("T4 failed refresh"));
  assert.ok(repeated.includes(join(env.root, "STATUS.md")));
  assert.ok(repeated.includes("unchanged"));
  state += "\nfindings:\n  info STATUS_UPDATE_FAILED";
  env.setState(state);
  assert.ok((await env.resume()).message.content.includes(detail));
  env.setState(state.replace("ev-build", "ev-rebuild"));
  assert.ok((await env.resume()).message.content.includes("ev-rebuild"));
});

test("Pi captures immutable request messages without provider configuration", async (t) => {
  const env = await setup(t);
  await env.resume();
  const messages = [{ role: "tool", tool_call_id: "call-1", content: "critical finding survives" }];
  assert.equal(await env.emit("before_provider_request", {
    payload: { messages, api_key: "never-store-this" } }), undefined);
  const files = readdirSync(join(env.root, "observations"));
  assert.equal(files.length, 1);
  const text = readFileSync(join(env.root, "observations", files[0]), "utf8");
  const delivered = JSON.parse(text);
  assert.equal(delivered.boundary, "pi.before_provider_request");
  assert.deepEqual(delivered.request_messages, messages);
  assert.ok(!text.includes("never-store-this"));
  messages[0].content = "changed later";
  assert.equal(readFileSync(join(env.root, "observations", files[0]), "utf8"), text);
});

for (const [readerState, findings] of [
  ["checked_empty", []], ["unavailable", [{ id: "UNREAD_ROW" }]],
]) {
  test(`Pi capture preserves reader state ${readerState}`, async (t) => {
    const env = await setup(t);
    await env.resume();
    const wire = JSON.stringify({ ok: true, data: { reader: { state: readerState, count: 0 } }, findings });
    await env.emit("before_provider_request", { payload: { messages: [{ role: "tool", content: wire }] } });
    const visible = JSON.parse(env.captures()[0].request_messages[0].content);
    assert.equal(visible.data.reader.state, readerState);
    assert.deepEqual(visible.findings, findings);
  });
}

test("Pi capture follows a created study and refuses an unavailable study", async (t) => {
  const env = await setup(t);
  const next = join(env.root, "next-study");
  mkdirSync(next);
  await env.emit("tool_result", { toolName: "mcp__myrmidon__study_create", isError: false,
    content: [{ type: "text", text: JSON.stringify({ ok: true, data: { workspace: next } }) }] });
  const payload = { messages: [{ role: "tool", content: "evidence" }] };
  await env.emit("before_provider_request", { payload });
  assert.equal(readdirSync(join(next, "observations")).length, 1);
  const absent = join(env.root, "not-an-existing-study");
  await env.emit("tool_result", { toolName: "mcp__myrmidon__study_open", isError: false,
    content: [], structuredContent: { ok: true, data: { workspace: absent } } });
  await env.emit("before_provider_request", { payload });
  assert.equal(existsSync(absent), false);
});

test("Pi compaction retains hash-checked full references", async (t) => {
  const env = await setup(t);
  await seedEvidence(env);
  await env.emit("session_compact", { reason: "threshold", willRetry: false });
  const retained = await context(env);
  assert.ok(JSON.stringify(retained.messages).includes("UNREAD_ROW"));
  assert.ok(JSON.stringify(retained.messages).includes("historical/unresolved"));
  const reference = JSON.parse(retained.messages.at(-1).content[0].text.split("Full references: ")[1]);
  const index = JSON.parse(readFileSync(reference.path, "utf8"));
  assert.equal(createHash("sha256").update(readFileSync(reference.path)).digest("hex"), reference.sha256);
  assert.equal(index.references[0].detail.path, "observations/full.json");
  assert.equal(index.references[0].detail.source_event, "ev-read");
});

test("Pi reload restores references from native session entries", async (t) => {
  const env = await setup(t);
  await seedEvidence(env);
  await env.reload();
  assert.ok(await includesFinding(env));
});

test("Pi unrelated successes do not resolve a retained finding", async (t) => {
  const env = await setup(t);
  const { checked, evidence } = await seedEvidence(env);
  for (let i = 0; i < 30; i++) {
    await env.emit("tool_result", { ...checked, toolName: "mcp__myrmidon__file_write",
      structuredContent: { ok: true, inputs: evidence.inputs } });
  }
  assert.ok(await includesFinding(env));
});

for (const [name, change] of [
  ["different parameters", { input: { path: "other.itp" } }],
  ["incomplete result", { detail: { path: "observations/short.json", sha256: "b".repeat(64), omitted_fields: ["findings"] } }],
  ["tool error", { isError: true }],
  ["different input hash", { inputs: [{ path: "system.itp", sha256: "c".repeat(64) }] }],
]) {
  test(`Pi does not resolve evidence with ${name}`, async (t) => {
    const env = await setup(t);
    const { checked, evidence } = await seedEvidence(env);
    await env.emit("tool_result", { ...checked, input: change.input ?? checked.input,
      isError: change.isError ?? false, structuredContent: { ok: true,
        inputs: change.inputs ?? evidence.inputs, detail: change.detail } });
    assert.ok(await includesFinding(env));
  });
}

test("Pi overflow retry captures retained evidence and compaction metadata", async (t) => {
  const env = await setup(t);
  await seedEvidence(env);
  await env.emit("session_compact", { reason: "overflow", willRetry: true });
  const retry = await context(env);
  await env.emit("before_provider_request", { payload: { messages: retry.messages } });
  assert.ok(env.captures().some((item) => item.compaction?.reason === "overflow" &&
    item.compaction.willRetry && JSON.stringify(item.request_messages).includes("UNREAD_ROW")));
});

test("Pi records successful recheck supersession across reload", async (t) => {
  const env = await setup(t);
  const { checked, evidence } = await seedEvidence(env);
  await env.emit("tool_result", { ...checked, toolCallId: "successful-recheck",
    structuredContent: { ok: true, provenance_id: "ev-recheck", inputs: evidence.inputs } });
  assert.equal(await context(env), undefined);
  const supersession = env.sessionEntries.find((entry) => entry.data.remove.length > 0);
  assert.equal(supersession.data.recheck.source_event, "ev-recheck");
  assert.equal(supersession.data.recheck.tool_call_id, "successful-recheck");
  await env.reload();
  assert.equal(await context(env), undefined);
  assert.ok(env.sessionEntries.some((entry) => entry.customType === "myrmidon.evidence"));
});

test("Pi bounds its notice while preserving all references in its index", async (t) => {
  const env = await setup(t);
  const { checked, evidence } = await seedEvidence(env);
  for (let i = 0; i < 40; i++) {
    await env.emit("tool_result", { ...checked, structuredContent: { ...evidence,
      inputs: [], findings: [{ id: `UNREAD_${i}` }],
      detail: { ...evidence.detail, path: `observations/detail-${i}.json` } } });
  }
  await env.emit("session_compact", { reason: "threshold", willRetry: false });
  const many = (await context(env)).messages.at(-1).content[0].text;
  assert.ok(Buffer.byteLength(many, "utf8") < 2048);
  assert.ok(many.includes("41 observation references, 41 finding IDs"));
  const reference = JSON.parse(many.split("Full references: ")[1]);
  const index = JSON.parse(readFileSync(reference.path, "utf8"));
  assert.equal(index.references.length, 41);
  assert.ok(index.references.some((item) => item.finding_ids.includes("UNREAD_39")));
});

test("Pi capture failure is visible and cleans its temporary file", async (t) => {
  const env = await setup(t);
  await env.resume();
  const warnings = [];
  t.mock.method(console, "warn", (message) => warnings.push(message));
  t.mock.method(fs, "linkSync", () => { throw new Error("capture storage unavailable"); });
  syncBuiltinESMExports();
  assert.equal(await env.emit("before_provider_request", {
    payload: { messages: [{ role: "tool", content: "evidence" }] } }), undefined);
  assert.ok(warnings.some((message) => message.includes("capture storage unavailable")));
  assert.ok(!readdirSync(join(env.root, "observations")).some((name) => name.startsWith(".delivery-")));
});

test("Pi retains shortened successful evidence without findings after compaction and reload", async (t) => {
  const env = await setup(t);
  await env.resume();
  const full = JSON.stringify({ ok: true, data: { rows: ["evidence".repeat(10000)] } });
  mkdirSync(join(env.root, "observations"));
  writeFileSync(join(env.root, "observations", "success.json"), full);
  const detail = { path: "observations/success.json",
    sha256: createHash("sha256").update(full).digest("hex"),
    omitted_fields: ["data"], source_event: "ev-success" };
  await env.emit("tool_result", { toolName: "mcp__myrmidon__file_read", input: { path: "large.txt" },
    toolCallId: "read-success", isError: false, content: [], structuredContent: { ok: true, detail } });
  await env.emit("session_compact", { reason: "threshold", willRetry: false });
  await env.reload();
  const retained = await context(env);
  assert.ok(retained);
  const reference = JSON.parse(retained.messages.at(-1).content[0].text.split("Full references: ")[1]);
  const index = JSON.parse(readFileSync(reference.path, "utf8"));
  assert.deepEqual(index.references[0].detail, detail);
  const recalled = readFileSync(join(env.root, index.references[0].detail.path), "utf8");
  assert.equal(recalled, full);
  assert.equal(createHash("sha256").update(recalled).digest("hex"), detail.sha256);
});

test("Pi closes the descriptor that carried the session's secret once it has read it", async (t) => {
  await setup(t);
  assert.throws(() => fs.fstatSync(Number(process.env.MYRMIDON_PERSON_FD)), { code: "EBADF" });
});

test("Pi captures a request retried with the same messages once, until a compaction", async (t) => {
  const env = await setup(t);
  await env.resume();
  const messages = [{ role: "user", content: "first turn" }];
  const longer = [...messages, { role: "assistant", content: "reply" }];
  const captured = [];
  for (const sent of [messages, messages, longer, messages, messages]) {
    await env.emit("before_provider_request", { payload: { messages: sent } });
    captured.push(env.captures().length);
  }
  await env.emit("session_compact", { reason: "threshold", willRetry: false });
  for (const sent of [messages, messages]) {
    await env.emit("before_provider_request", { payload: { messages: sent } });
    captured.push(env.captures().length);
  }
  assert.deepEqual(captured, [1, 1, 2, 3, 3, 4, 5]);
});

test("Pi registers each endpoint in its dialect and /tokens resumes the session at the relay", async (t) => {
  const http = await import("node:http");
  const ceilingCalls = [];
  const relayServer = http.createServer((req, res) => {
    let body = "";
    req.on("data", (chunk) => { body += chunk.toString("utf8"); });
    req.on("end", () => {
      ceilingCalls.push({ url: req.url, person: req.headers["x-myrmidon-person"], body: JSON.parse(body || "{}") });
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ max_tokens: 20_000_000, max_uncached_tokens: 8_000_000 }));
    });
  });
  await new Promise((resolve) => relayServer.listen(0, "127.0.0.1", resolve));
  t.after(() => relayServer.close());
  const relayBase = `http://127.0.0.1:${relayServer.address().port}`;
  const prevRelay = process.env.MYRMIDON_RELAY;
  process.env.MYRMIDON_RELAY = JSON.stringify({
    base: relayBase,
    token: "relay-tok",
    endpoints: [
      { name: "anth", api: "anthropic-messages", models: ["claude-sonnet-4-5"] },
      { name: "oai", models: ["gpt-5"] },
    ],
  });
  t.after(() => {
    if (prevRelay === undefined) delete process.env.MYRMIDON_RELAY;
    else process.env.MYRMIDON_RELAY = prevRelay;
  });
  const { default: register } = await import("../../src/myrmidon/server/clients/pi/extensions/myrmidon.ts");
  const providers = new Map();
  const commands = new Map();
  const notices = [];
  register({
    on() {},
    appendEntry() {},
    sendMessage() {},
    registerProvider: (name, cfg) => providers.set(name, cfg),
    registerCommand: (name, cmd) => commands.set(name, cmd),
  });
  assert.equal(providers.get("anth").api, "anthropic-messages");
  assert.equal(providers.get("oai").api, "openai-completions");
  const uiCtx = { hasUI: true, ui: { notify: (msg, level) => notices.push({ msg, level }) } };
  for (const args of ["30000000 8000000", "30000000", "", "uncached 8000000", "1 2 3"]) {
    await commands.get("tokens").handler(args, uiCtx);
  }
  assert.deepEqual(ceilingCalls.map((c) => c.body), [
    { max_tokens: 30_000_000, max_uncached_tokens: 8_000_000 },
    { max_tokens: 30_000_000 },
    {},
  ]);
  assert.deepEqual(notices.map((n) => n.level), ["info", "info", "info", "warning", "warning"]);
  assert.ok(ceilingCalls.every((c) => c.person === "the-session-secret"));
});
