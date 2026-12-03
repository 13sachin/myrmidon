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
  const commands = new Map();
  const providers = new Map();
  const sent = [];
  const load = () => register({
    on: (name, handler) => hooks.set(name, handler),
    appendEntry: (customType, data) => sessionEntries.push({ type: "custom", customType, data }),
    registerCommand: (name, command) => commands.set(name, command),
    registerProvider: (name, provider) => providers.set(name, provider),
    sendMessage: (message, options) => sent.push({ message, options }),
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
  return { root, calls, hooks, ctx, sessionEntries, sent, emit, resume, reload, captures,
    commands, providers, setState: (value) => { state = value; } };
}

// the session's relay as the launcher names it to the client, for one test
function relayed(t, endpoints) {
  process.env.MYRMIDON_RELAY = JSON.stringify({ base: "http://relay.invalid", token: "session-token", endpoints });
  t.after(() => { delete process.env.MYRMIDON_RELAY; });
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

/** The retained-evidence message a compaction makes the extension send, if any. */
async function notice(env, event = { reason: "threshold", willRetry: false }) {
  const before = env.sent.length;
  await env.emit("session_compact", event);
  return env.sent.slice(before).find((item) => item.message.customType === "myrmidon.retained");
}
const noticeText = async (env, event) => (await notice(env, event))?.message.content;
const includesFinding = async (env) => String(await noticeText(env)).includes("UNREAD_ROW");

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
  assert.ok(repeated.includes('full evidence: "STATUS.md"'));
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

test("Pi compaction retains hash-checked full references, at a path inside the study", async (t) => {
  const env = await setup(t);
  await seedEvidence(env);
  const { message, options } = await notice(env);
  assert.equal(options.triggerTurn, false);
  assert.ok(message.content.includes("UNREAD_ROW"));
  const reference = JSON.parse(message.content.split("Full references: ")[1]);
  assert.match(reference.path, /^observations\/retained-pi-[0-9a-f-]+\.json$/);
  const index = JSON.parse(readFileSync(join(env.root, reference.path), "utf8"));
  assert.equal(createHash("sha256").update(readFileSync(join(env.root, reference.path))).digest("hex"),
    reference.sha256);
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

test("Pi says retained evidence once per compaction, and never rewrites a turn's messages", async (t) => {
  const env = await setup(t);
  await seedEvidence(env);
  const told = () => env.sent.filter((item) => item.message.customType === "myrmidon.retained").length;
  await env.emit("session_start");  // a resumed session: its study is known at the next user turn
  await env.emit("session_compact", { reason: "threshold", willRetry: false });
  const counts = [told()];
  for (let turn = 0; turn < 2; turn++) {
    await env.resume();
    counts.push(told());
  }
  await env.emit("session_compact", { reason: "threshold", willRetry: false });
  counts.push(told());
  assert.deepEqual([counts, env.hooks.has("context")], [[0, 1, 1, 2], false]);
});

test("Pi overflow retry captures retained evidence and compaction metadata", async (t) => {
  const env = await setup(t);
  await seedEvidence(env);
  const said = await noticeText(env, { reason: "overflow", willRetry: true });
  const retry = [{ role: "user", content: [{ type: "text", text: said }] }];
  await env.emit("before_provider_request", { payload: { messages: retry } });
  assert.ok(env.captures().some((item) => item.compaction?.reason === "overflow" &&
    item.compaction.willRetry && JSON.stringify(item.request_messages).includes("UNREAD_ROW")));
});

test("Pi records successful recheck supersession across reload", async (t) => {
  const env = await setup(t);
  const { checked, evidence } = await seedEvidence(env);
  await env.emit("tool_result", { ...checked, toolCallId: "successful-recheck",
    structuredContent: { ok: true, provenance_id: "ev-recheck", inputs: evidence.inputs } });
  assert.equal(await notice(env), undefined);
  const supersession = env.sessionEntries.find((entry) => entry.data.remove.length > 0);
  assert.equal(supersession.data.recheck.source_event, "ev-recheck");
  assert.equal(supersession.data.recheck.tool_call_id, "successful-recheck");
  await env.reload();
  assert.equal(await notice(env), undefined);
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
  const many = await noticeText(env);
  assert.ok(Buffer.byteLength(many, "utf8") < 2048);
  assert.ok(many.includes("41 observation references, 41 finding IDs"));
  const reference = JSON.parse(many.split("Full references: ")[1]);
  const index = JSON.parse(readFileSync(join(env.root, reference.path), "utf8"));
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
  await env.reload();
  const retained = await noticeText(env);
  assert.ok(retained);
  const reference = JSON.parse(retained.split("Full references: ")[1]);
  const index = JSON.parse(readFileSync(join(env.root, reference.path), "utf8"));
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

test("Pi registers each relay endpoint in the dialect it speaks", async (t) => {
  relayed(t, [{ name: "messages", api: "anthropic-messages", models: ["m1"] },
    { name: "completions", models: ["m2"], max_output_tokens: 65_536 }]);
  const env = await setup(t);
  assert.deepEqual([...env.providers].map(([name, provider]) => [name, provider.api, provider.models[0].maxTokens]),
    [["messages", "anthropic-messages", 32_768], ["completions", "openai-completions", 65_536]]);
});

// (a result's findings, the fields its delivery left out): whether its evidence is retained
for (const [findings, omitted, retained] of [
  [[{ id: "RUNS_IN_SESSION", severity: "info" }], [], false],
  [[{ id: "RUNS_IN_SESSION", severity: "info" }, { id: "UNREAD_ROW", severity: "warn" }], [], true],
  [[{ id: "RUNS_IN_SESSION", severity: "info" }], ["rows"], true],
]) {
  test(`Pi retains evidence of ${JSON.stringify(findings)} omitting ${omitted}: ${retained}`, async (t) => {
    const env = await setup(t);
    await env.resume();
    const detail = { path: "observations/run.json", sha256: "d".repeat(64), omitted_fields: omitted };
    await env.emit("tool_result", { toolName: "mcp__myrmidon__stage_run", input: { stage: "em" },
      toolCallId: "run", isError: false, content: [], structuredContent: { ok: true, findings, detail } });
    assert.equal(Boolean(await notice(env)), retained);
  });
}

test("Pi resumes a stopped session at the relay with the person's secret", async (t) => {
  relayed(t, []);
  const env = await setup(t);
  const sent = [];
  t.mock.method(globalThis, "fetch", async (url, request) => {
    sent.push([url, request.headers["X-Myrmidon-Person"], JSON.parse(request.body)]);
    return { json: async () => ({ max_tokens: 30_000_000, max_uncached_tokens: 8_000_000 }) };
  });
  const levels = [];
  const ctx = { ...env.ctx, ui: { notify: (_message, level) => levels.push(level) } };
  for (const args of ["30000000 8000000", "30000000", "", "uncached 8000000", "1 2 3"]) {
    await env.commands.get("tokens").handler(args, ctx);
  }
  const posted = (body) => ["http://relay.invalid/_ceiling", "the-session-secret", body];
  assert.deepEqual(sent, [posted({ max_tokens: 30_000_000, max_uncached_tokens: 8_000_000 }),
    posted({ max_tokens: 30_000_000 }), posted({})]);
  assert.deepEqual(levels, ["info", "info", "info", "warning", "warning"]);
});
