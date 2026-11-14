import assert from "node:assert/strict";
import childProcess from "node:child_process";
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

test("Pi injects reconciled context on each user turn, including resume", async (t) => {
  const root = mkdtempSync(join(tmpdir(), "study-client-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  mkdirSync(join(root, ".pi"));
  writeFileSync(join(root, ".pi", "mcp.json"), JSON.stringify({
    mcpServers: { myrmidon: { command: "harness", args: ["serve"] } },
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
  register({
    on: (name, handler) => hooks.set(name, handler),
    registerCommand() {}, registerProvider() {}, sendMessage() {},
  });
  const ctx = { cwd: root, hasUI: false };
  await hooks.get("session_start")({}, ctx);
  const start = hooks.get("before_agent_start");
  const first = await start({ messageType: "user" }, ctx);
  assert.ok(first.message.content.includes(state));
  assert.equal(await start({ messageType: "custom" }, ctx), undefined);
  state = "COMPLETED not collected observed at T2";
  const resumed = await start({ messageType: "user" }, ctx);
  assert.ok(resumed.message.content.includes(state));
  assert.equal(calls.filter((args) => args.includes("open")).length, 2);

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
});
