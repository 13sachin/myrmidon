import assert from "node:assert/strict";
import childProcess from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, readdirSync, existsSync, rmSync } from "node:fs";
import { syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

test("Pi injects reconciled context on each user turn, including resume", async (t) => {
  const root = mkdtempSync(join(tmpdir(), "study-client-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  mkdirSync(join(root, ".pi"));
  writeFileSync(join(root, ".pi", "mcp.json"), JSON.stringify({
    mcpServers: { myrmidon: { command: "harness", args: ["serve", "--delivery-limit", "20480",
      "--delivery-unit", "bytes"] } },
  }));
  const calls = [];
  let state = "RUNNING observed at T1";
  t.mock.method(childProcess, "spawnSync", (_command, args) => {
    calls.push(args);
    return { status: 0, stdout: args.includes("open") ? state : "{}", stderr: "" };
  });
  syncBuiltinESMExports();
  t.after(() => { t.mock.restoreAll(); syncBuiltinESMExports(); });
  const { default: register } = await import("../../src/myrmidon/clients/pi/extensions/myrmidon.ts");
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
  let start = hooks.get("before_agent_start");
  const first = await start({ messageType: "user" }, ctx);
  assert.ok(first.message.content.includes(state));
  assert.equal(await start({ messageType: "custom" }, ctx), undefined);
  state = "COMPLETED not collected observed at T2";
  const resumed = await start({ messageType: "user" }, ctx);
  assert.ok(resumed.message.content.includes(state));
  assert.equal(calls.filter((args) => args.includes("open")).length, 2);
  assert.deepEqual(calls.find((args) => args.includes("open")), ["study", "open"]);

  const detail = 'study_position: {"source_event":"ev-build","files":["system.gro"]}';
  writeFileSync(join(root, "STATUS.md"), "full recorded evidence");
  state = `study: built\nfreshness: T3\n${detail}\nparsed:\n  workspace  ${root}`;
  assert.ok((await start({ messageType: "user" }, ctx)).message.content.includes(detail));
  state = state.replace("T3", "T4 failed refresh");
  const repeated = (await start({ messageType: "user" }, ctx)).message.content;
  assert.ok(!repeated.includes(detail));
  assert.ok(repeated.includes("T4 failed refresh"));
  assert.ok(repeated.includes(join(root, "STATUS.md")));
  assert.ok(repeated.includes("unchanged"));
  state += "\nfindings:\n  info STATUS_UPDATE_FAILED";
  assert.ok((await start({ messageType: "user" }, ctx)).message.content.includes(detail));
  state = state.replace("ev-build", "ev-rebuild");
  assert.ok((await start({ messageType: "user" }, ctx)).message.content.includes("ev-rebuild"));
  const messages = [{ role: "tool", tool_call_id: "call-1", content: "critical finding survives" }];
  let capture = hooks.get("before_provider_request");
  assert.equal(await capture({ payload: { messages, api_key: "never-store-this" } }, ctx), undefined);
  const files = readdirSync(join(root, "observations")).filter((name) => name.startsWith("delivery-pi-"));
  assert.equal(files.length, 1);
  const text = readFileSync(join(root, "observations", files[0]), "utf8");
  const delivered = JSON.parse(text);
  assert.equal(delivered.boundary, "pi.before_provider_request");
  assert.deepEqual(delivered.request_messages, messages);
  assert.ok(!text.includes("never-store-this"));
  messages[0].content = "changed later";
  assert.equal(readFileSync(join(root, "observations", files[0]), "utf8"), text);
  for (const readerState of ["checked_empty", "unavailable"]) {
    const wire = JSON.stringify({ ok: true, data: { reader: { state: readerState, count: 0 } },
      findings: readerState === "unavailable" ? [{ id: "UNREAD_ROW" }] : [] });
    await capture({ payload: { messages: [{ role: "tool", content: wire }] } }, ctx);
    const captured = readdirSync(join(root, "observations"))
      .filter((name) => name.startsWith("delivery-pi-"))
      .map((name) => JSON.parse(readFileSync(join(root, "observations", name), "utf8")))
      .find((item) => item.request_messages[0]?.content === wire);
    assert.ok(captured);
    const visible = JSON.parse(captured.request_messages[0].content);
    assert.equal(visible.data.reader.state, readerState);
    assert.equal(visible.findings.length > 0, readerState === "unavailable");
  }
  const next = join(root, "next-study");
  mkdirSync(next);
  await hooks.get("tool_result")({ toolName: "mcp__myrmidon__study_create", isError: false,
    content: [{ type: "text", text: JSON.stringify({ ok: true, data: { workspace: next } }) }] }, ctx);
  await capture({ payload: { messages } }, ctx);
  assert.equal(readdirSync(join(next, "observations")).length, 1);
  const absent = join(root, "not-an-existing-study");
  await hooks.get("tool_result")({ toolName: "mcp__myrmidon__study_open", isError: false,
    content: [], structuredContent: { ok: true, data: { workspace: absent } } }, ctx);
  await capture({ payload: { messages } }, ctx);
  assert.equal(existsSync(absent), false);
  await hooks.get("tool_result")({ toolName: "mcp__myrmidon__study_open", isError: false,
    content: [], structuredContent: { ok: true, data: { workspace: root } } }, ctx);
  const evidence = { ok: true, findings: [{ id: "UNREAD_ROW", message: "row unavailable" }],
    inputs: [{ path: "system.itp", sha256: "a".repeat(64) }],
    detail: { path: "observations/full.json", sha256: "b".repeat(64), source_event: "ev-read",
      omitted_fields: [] } };
  writeFileSync(join(root, "observations", "full.json"), JSON.stringify(evidence));
  const checked = { toolName: "mcp__myrmidon__file_check", input: { path: "system.itp" },
    isError: false, content: [], structuredContent: evidence };
  await hooks.get("tool_result")(checked, ctx);
  await hooks.get("session_compact")({ reason: "threshold", willRetry: false }, ctx);
  let context = hooks.get("context");
  const retained = await context({ messages: [] }, ctx);
  assert.ok(JSON.stringify(retained.messages).includes("UNREAD_ROW"));
  assert.ok(JSON.stringify(retained.messages).includes("historical/unresolved"));
  const notice = retained.messages.at(-1).content[0].text;
  const reference = JSON.parse(notice.split("Full references: ")[1]);
  const index = JSON.parse(readFileSync(reference.path, "utf8"));
  assert.equal(createHash("sha256").update(readFileSync(reference.path)).digest("hex"), reference.sha256);
  assert.equal(index.references[0].detail.path, "observations/full.json");
  assert.equal(index.references[0].detail.source_event, "ev-read");
  // Reload from the client's session metadata, after the original tool text is gone.
  load();
  start = hooks.get("before_agent_start");
  capture = hooks.get("before_provider_request");
  context = hooks.get("context");
  await hooks.get("session_start")({}, ctx);
  await start({ messageType: "user" }, ctx);
  assert.ok(JSON.stringify((await context({ messages: [] }, ctx)).messages).includes("UNREAD_ROW"));
  // Many unrelated successes do not resolve the reader's finding.
  for (let i = 0; i < 30; i++) {
    await hooks.get("tool_result")({ ...checked, toolName: "mcp__myrmidon__file_write",
      structuredContent: { ok: true, inputs: evidence.inputs } }, ctx);
  }
  assert.ok(JSON.stringify((await context({ messages: [] }, ctx)).messages).includes("UNREAD_ROW"));
  for (const change of [
    { input: { path: "other.itp" }, structuredContent: { ok: true, inputs: evidence.inputs } },
    { structuredContent: { ok: true, inputs: evidence.inputs,
      detail: { ...evidence.detail, omitted_fields: ["findings"] } } },
    { isError: true, structuredContent: { ok: true, inputs: evidence.inputs } },
  ]) {
    await hooks.get("tool_result")({ ...checked, ...change }, ctx);
    assert.ok(JSON.stringify((await context({ messages: [] }, ctx)).messages).includes("UNREAD_ROW"));
  }
  await hooks.get("session_compact")({ reason: "overflow", willRetry: true }, ctx);
  const retry = await context({ messages: [] }, ctx);
  await capture({ payload: { messages: retry.messages } }, ctx);
  const captures = readdirSync(join(root, "observations"))
    .filter((name) => name.startsWith("delivery-pi-"))
    .map((name) => JSON.parse(readFileSync(join(root, "observations", name), "utf8")));
  assert.ok(captures.some((item) => item.compaction?.reason === "overflow" &&
    item.compaction.willRetry && JSON.stringify(item.request_messages).includes("UNREAD_ROW")));
  // A changed input identity is not a successful recheck of the same evidence.
  await hooks.get("tool_result")({ ...checked, structuredContent: { ok: true,
    inputs: [{ path: "system.itp", sha256: "c".repeat(64) }] } }, ctx);
  assert.ok(JSON.stringify((await context({ messages: [] }, ctx)).messages).includes("UNREAD_ROW"));
  await hooks.get("tool_result")({ ...checked, toolCallId: "successful-recheck",
    structuredContent: { ok: true, provenance_id: "ev-recheck", inputs: evidence.inputs } }, ctx);
  assert.equal(await context({ messages: [] }, ctx), undefined);
  const supersession = sessionEntries.find((entry) => entry.data.remove.length > 0);
  assert.equal(supersession.data.recheck.source_event, "ev-recheck");
  assert.equal(supersession.data.recheck.tool_call_id, "successful-recheck");
  load();
  start = hooks.get("before_agent_start");
  capture = hooks.get("before_provider_request");
  context = hooks.get("context");
  await hooks.get("session_start")({}, ctx);
  await start({ messageType: "user" }, ctx);
  assert.equal(await context({ messages: [] }, ctx), undefined);
  assert.ok(sessionEntries.some((entry) => entry.customType === "myrmidon.evidence"));
  // The notice stays bounded while its immutable index preserves every reference.
  for (let i = 0; i < 40; i++) {
    await hooks.get("tool_result")({ ...checked, structuredContent: { ...evidence,
      inputs: [], findings: [{ id: `UNREAD_${i}` }],
      detail: { ...evidence.detail, path: `observations/detail-${i}.json` } } }, ctx);
  }
  await hooks.get("session_compact")({ reason: "threshold", willRetry: false }, ctx);
  const many = (await context({ messages: [] }, ctx)).messages.at(-1).content[0].text;
  assert.ok(Buffer.byteLength(many, "utf8") < 2048);
  assert.ok(many.includes("40 observation references, 40 finding IDs"));
  const manyReference = JSON.parse(many.split("Full references: ")[1]);
  const manyIndex = JSON.parse(readFileSync(manyReference.path, "utf8"));
  assert.equal(manyIndex.references.length, 40);
  assert.ok(manyIndex.references.some((item) => item.finding_ids.includes("UNREAD_39")));
  const warnings = [];
  t.mock.method(console, "warn", (message) => warnings.push(message));
  t.mock.method(fs, "linkSync", () => { throw new Error("capture storage unavailable"); });
  syncBuiltinESMExports();
  assert.equal(await capture({ payload: { messages } }, ctx), undefined);
  assert.ok(warnings.some((message) => message.includes("capture storage unavailable")));
  assert.ok(!readdirSync(join(root, "observations")).some((name) => name.startsWith(".delivery-")));
});
