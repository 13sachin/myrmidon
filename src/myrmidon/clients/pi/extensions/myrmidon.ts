/**
 * Myrmidon's presence inside Pi: harness code beside the person.
 *
 * Through MCP the harness only ever hears tool calls, which are the model's. What is the
 * person's, or the harness's own to check, happens here, in Pi's process:
 *
 * - the approval: when `mandate_write` returns a mandate that is ready, the person is asked
 *   in the chat, and their yes runs `myrmidon approve` as them; a shell spelling of the
 *   same act is blocked. Without a UI (`pi -p`) it fails closed and names the terminal
 *   verb;
 * - the look before each user turn: where the study stands, as model context, and the
 *   study's one-line state in the footer;
 * - the views: /status, /plan, /inbox, /approve, /answer;
 * - the provider: every endpoint in endpoints.toml, registered at load at the session's
 *   relay, which holds the keys outside the sandbox; the client holds the session's token.
 *
 * The extension holds no logic about mandates or findings: the CLI renders, the CLI
 * records, the server checks, and all run from the install named in `.pi/mcp.json`.
 */

import { spawnSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { existsSync, readFileSync, mkdirSync, writeFileSync, linkSync, unlinkSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { join, relative, isAbsolute } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";

const SERVER = "myrmidon";
const TOOL = (name: string) => `mcp__${SERVER}__${name}`;
const MANDATE_TOOL = TOOL("mandate_write");
/** A shell spelling of the approval, the person's act: `myrmidon approve` however the
 *  words are tokenised (a shell line, a list of words, `python -m myrmidon.cli`). Reading
 *  the ledger or the source is not the act and passes. */
const SHELL_APPROVAL = /\bmyrmidon(?:\.cli)?\b[^\w\n]*\bapprove\b/;
/** Pi's own process carries PI_CODING_AGENT too, so every call names its channel. */
const VIA = ["--via", "pi-extension"];
/** How often the footer may ask the harness for the study's state. */
const STATUS_EVERY_MS = 10_000;

interface ServerEntry {
  command: string;
  args: string[];
}

interface ApprovalView {
  study: string;
  digest: string;
  question: string;
  cost: string;
  choices?: string[];
  ceiling_core_h: number;
  revision?: number;
  blocked?: string;
  approved?: boolean;
  text: string;
}

interface RelayView {
  base: string;
  token: string;
  endpoints: { name: string; context_window?: number | null; models: string[] }[];
}

/** Where the session's relay is, as the launcher names it in MYRMIDON_RELAY; undefined for a
 *  session the launcher did not start. */
function relayView(): RelayView | undefined {
  const text = process.env.MYRMIDON_RELAY;
  if (!text) return undefined;
  try {
    const view = JSON.parse(text);
    return view && typeof view.base === "string" && Array.isArray(view.endpoints) ? view : undefined;
  } catch {
    return undefined;
  }
}

// ---------------------------------------------------------------- the install

function readServers(path: string): Record<string, ServerEntry> {
  if (!existsSync(path)) return {};
  try {
    const data = JSON.parse(readFileSync(path, "utf8"));
    return (data && typeof data === "object" && data.mcpServers) || {};
  } catch {
    return {};
  }
}

/** The server entry Pi starts for this project: project `.pi/mcp.json`, then the user's. */
function serverEntry(cwd: string): ServerEntry | undefined {
  const agentDir = process.env.PI_CODING_AGENT_DIR || join(homedir(), ".pi", "agent");
  for (const path of [join(cwd, ".pi", "mcp.json"), join(agentDir, "mcp.json")]) {
    const entry = readServers(path)[SERVER];
    if (entry && typeof entry.command === "string") {
      return { command: entry.command, args: Array.isArray(entry.args) ? entry.args.map(String) : [] };
    }
  }
  return undefined;
}

/** The myrmidon command line in the server's world: the program the server entry names,
 *  then the command. The entry names no study — the server finds the project from its
 *  working directory, and so does each command, run where the session is. */
function cli(entry: ServerEntry, command: string[]): string[] {
  const at = entry.args.indexOf("serve");
  const program = at < 0 ? entry.args : entry.args.slice(0, at);
  return [entry.command, ...program, ...command];
}

function run(argv: string[], cwd: string, timeout = 120_000): { status: number; stdout: string; stderr: string } {
  const out = spawnSync(argv[0], argv.slice(1), { cwd, encoding: "utf8", timeout });
  return { status: out.status ?? 1, stdout: out.stdout ?? "", stderr: out.stderr ?? "" };
}

// ---------------------------------------------------------------- the approval

/** What the dialog itself shows: the cost, every choice made for the researcher a line
 *  each, and the digest, with the full mandate already in the transcript above it. */
function dialogText(view: ApprovalView): string {
  return [view.question, "",
    `cost      ${view.cost}`,
    ...(view.choices ?? []),
    `revision  ${view.revision}`,
    `digest    ${view.digest.slice(0, 12)} — the approval is recorded against this`].join("\n");
}

const TERMINAL_VERB =
  "Approving is the researcher's act. Say the stages and their cost in core-hours and end the turn; " +
  "they approve at a terminal with `myrmidon approve`.";

/** The approval, as a person gives it in the chat. Returns what the model is told. */
async function approveInChat(pi: ExtensionAPI, ctx: ExtensionContext): Promise<{ reason: string; approved: boolean }> {
  const entry = serverEntry(ctx.cwd);
  if (!entry) {
    return { approved: false, reason: `no ${SERVER} server entry found for this project; ${TERMINAL_VERB}` };
  }
  if (!ctx.hasUI) {
    // print and JSON modes: nobody can be asked, so the gate fails closed
    return { approved: false, reason: `nobody is at the keyboard in this mode. ${TERMINAL_VERB}` };
  }
  const approve = cli(entry, ["approve"]);
  const shown = run([...approve, "--show", "--json", ...VIA], ctx.cwd);
  if (shown.status !== 0) {
    // the view names what blocks it; that, not the view, is the line the researcher reads
    let blocks: string[] = [];
    try {
      const refused: ApprovalView = JSON.parse(shown.stdout);
      blocks = [refused.blocked ?? ""].filter(Boolean);
    } catch {
      // not a view: the command's own words below say why
    }
    const why = blocks.length ? blocks.join("\n") : (shown.stdout + shown.stderr).trim();
    return { approved: false, reason: `it cannot be approved as it stands: ${why}` };
  }
  let view: ApprovalView;
  try {
    view = JSON.parse(shown.stdout);
  } catch {
    return { approved: false, reason: `myrmidon approve --show returned no readable view:\n${shown.stdout.slice(0, 2000)}` };
  }
  // the mandate in full goes into the transcript, where it scrolls; the dialog stays short.
  // The model reads this message too, so it says what it is: a rendering, not an approval
  if (view.approved) {
    // a second result for a mandate already approved: the researcher is not asked twice
    return { approved: true, reason: `mandate revision ${view.revision} is approved already.` };
  }
  pi.sendMessage({
    customType: `${SERVER}.mandate`,
    content:
      "The mandate as the approval dialog shows it to the researcher. This message approves " +
      "nothing; the researcher's answer follows it.\n\n" + view.text,
    display: true,
  });
  const title = `Approve mandate revision ${view.revision}, at most ${view.ceiling_core_h} core-h?`;
  const yes = await ctx.ui.confirm(title, dialogText(view));
  if (!yes) {
    return {
      approved: false,
      reason:
        `the researcher did not approve revision ${view.revision}. ` +
        "Ask what they would change, or end the turn.",
    };
  }
  const done = run([...approve, "--study", view.study, "--digest", view.digest, "--yes", ...VIA, "--json"], ctx.cwd);
  if (done.status !== 0) {
    const why = (done.stdout + done.stderr).trim();
    return { approved: false, reason: `the approval was not recorded:\n${why}` };
  }
  let result: { event: string; approver: string; summary: string };
  try {
    result = JSON.parse(done.stdout.trim().split("\n").pop() ?? "");
  } catch {
    return { approved: false, reason: `approval recorded, but its result was unreadable:\n${done.stdout.slice(0, 2000)}` };
  }
  ctx.ui.notify(`approved by ${result.approver} — ${result.summary}`, "info");
  return {
    approved: true,
    reason: `Approved by ${result.approver}: ${result.summary}. ` +
      "Carry the stages out call by call under it; each submission is checked against it.",
  };
}

/** Whether a `mandate_write` result says the mandate is ready for the researcher: the
 *  observation's JSON in the text Pi shows, or in the raw result when that text was cut. */
function mandateReady(content: { type: string; text?: string }[], raw?: unknown): boolean {
  const texts = content.filter((p) => p.type === "text" && p.text).map((p) => p.text as string);
  const shaped = raw as { content?: { text?: string }[]; data?: { status?: string } } | undefined;
  if (shaped?.data?.status === "ready") return true;
  const full = shaped?.content ?? [];
  for (const text of [...texts, ...full.map((p) => p.text ?? "")]) {
    try {
      const result = JSON.parse(text);
      // a tool's own fields arrive under `data`
      if (result && result.data?.status === "ready" && result.ok !== false) return true;
    } catch {
      // not the observation's JSON as a whole: a cut text still names its status
      if (/"ok":\s*true/.test(text) && /"status":\s*"ready"/.test(text)) return true;
    }
  }
  return false;
}

interface EvidenceReference {
  path: string; sha256: string; source_event?: string; delivery_id?: string; omitted_fields?: string[];
}
interface ModelObservation {
  ok: boolean;
  provenance_id?: string;
  data?: { workspace?: unknown };
  inputs?: { path: string; sha256: string }[];
  findings?: { id: string }[];
  error?: { code?: string };
  detail?: EvidenceReference;
}

function stableJson(value: unknown): string {
  return JSON.stringify(value, (_key, item) => item && typeof item === "object" && !Array.isArray(item)
    ? Object.fromEntries(Object.entries(item).sort(([a], [b]) => a.localeCompare(b))) : item);
}

function writeObservation(study: string, prefix: string, payload: unknown): EvidenceReference {
  const directory = join(study, "observations");
  mkdirSync(directory, { recursive: true });
  const within = relative(realpathSync(study), realpathSync(directory));
  if (within.startsWith("..") || isAbsolute(within)) throw new Error("delivery directory outside study");
  const id = randomUUID();
  const temporary = join(directory, `.delivery-${id}`);
  const path = join(directory, `${prefix}-${id}.json`);
  const text = JSON.stringify(payload, null, 2);
  try {
    writeFileSync(temporary, text, { encoding: "utf8", flag: "wx" });
    linkSync(temporary, path);
  } finally {
    try { if (existsSync(temporary)) unlinkSync(temporary); }
    catch (error) { console.warn(`Model delivery capture cleanup failed: ${String(error)}`); }
  }
  return { path, sha256: createHash("sha256").update(text).digest("hex") };
}

function observation(value: unknown, depth = 0): ModelObservation | undefined {
  if (depth > 4) return undefined;
  if (typeof value === "string") {
    try { return observation(JSON.parse(value), depth + 1); } catch { return undefined; }
  }
  if (!value || typeof value !== "object") return undefined;
  const shaped = value as { ok?: unknown; structuredContent?: unknown; result?: unknown;
    content?: { type?: string; text?: string }[] };
  if (typeof shaped.ok === "boolean") return value as ModelObservation;
  for (const inner of [shaped.structuredContent, shaped.result,
    ...(Array.isArray(shaped.content) ? shaped.content.filter((p) => p.type === "text").map((p) => p.text) : [])]) {
    const found = observation(inner, depth + 1);
    if (found) return found;
  }
  return undefined;
}

// ---------------------------------------------------------------- the extension

export default function (pi: ExtensionAPI) {
  let snapshot: { path: string; detail: string } | undefined;
  let activeStudy: string | undefined;
  type Retained = { tool: string; identity?: string; finding_ids: string[]; detail: EvidenceReference };
  type EvidenceChange = { study: string; remove: string[]; add?: Retained;
    recheck?: { tool_call_id: string; source_event?: string; identity: string } };
  const retained = new Map<string, Map<string, Retained>>();
  const indexes = new Map<string, { signature: string; reference: EvidenceReference }>();
  let lastCompaction: { reason: string; willRetry: boolean } | undefined;
  // a ready mandate the researcher has yet to be asked about, once the model's turn ends;
  // and whether the approval dialog is open now, so /approve does not open a second
  let approvalDue = false;
  let dialogOpen = false;
  let statusAt = 0;

  // -- the provider: every endpoint, at the session's relay (server/relay.py), which holds
  // the keys outside the sandbox; the client holds only the session's token. A session the
  // launcher did not start has no relay, and Pi's own providers stand.
  const relay = relayView();
  for (const ep of relay?.endpoints ?? []) {
    if (!ep.models.length) continue;
    pi.registerProvider(ep.name, {
      name: `${ep.name} (myrmidon endpoints.toml, through the session's relay)`,
      baseUrl: `${relay!.base}/${ep.name}`,
      apiKey: relay!.token,
      api: "openai-completions",
      models: ep.models.map((id) => ({
        id,
        name: id,
        reasoning: false,
        input: ["text"],
        contextWindow: ep.context_window ?? 128_000,
        maxTokens: 16_384,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      })),
    });
  }

  const refreshStatus = (ctx: ExtensionContext, force = false) => {
    if (!ctx.hasUI) return;
    const now = Date.now();
    if (!force && now - statusAt < STATUS_EVERY_MS) return;
    statusAt = now;
    const entry = serverEntry(ctx.cwd);
    if (!entry) return;
    const out = run(cli(entry, ["statusline"]), ctx.cwd, 20_000);
    if (out.status === 0 && out.stdout.trim()) ctx.ui.setStatus(SERVER, out.stdout.trim());
  };

  const show = (ctx: ExtensionContext, command: string[]) => {
    const entry = serverEntry(ctx.cwd);
    if (!entry) {
      ctx.ui.notify(`no ${SERVER} server entry found for this project`, "error");
      return;
    }
    const out = run(cli(entry, command), ctx.cwd);
    const text = (out.stdout + (out.status === 0 ? "" : "\n" + out.stderr)).trim() || "(nothing)";
    pi.sendMessage({ customType: `${SERVER}.${command[0]}`, content: text, display: true });
  };

  // -- the session: the footer at start, reconciliation at each user turn boundary
  pi.on("session_start", async (_event, ctx) => {
    snapshot = undefined;
    activeStudy = undefined;
    lastCompaction = undefined;
    retained.clear();
    indexes.clear();
    // Custom session entries survive client compaction without becoming model messages.
    // Replay only the selected branch, so a fork cannot inherit later resolutions.
    for (const entry of ctx.sessionManager.getBranch()) {
      if (entry.type !== 'custom' || entry.customType !== 'myrmidon.evidence') continue;
      const change = entry.data as EvidenceChange | undefined;
      if (!change || typeof change.study !== 'string' || !Array.isArray(change.remove)) continue;
      let entries = retained.get(change.study);
      if (!entries) { entries = new Map(); retained.set(change.study, entries); }
      for (const key of change.remove) entries.delete(key);
      if (change.add?.detail?.path && Array.isArray(change.add.finding_ids)) {
        entries.set(change.add.detail.path, change.add);
      }
    }
    approvalDue = false;
    refreshStatus(ctx, true);
  });

  pi.on("before_agent_start", async (event, ctx) => {
    if (event.messageType !== "user") return undefined;
    const entry = serverEntry(ctx.cwd);
    if (!entry) return undefined;
    // `study open`: what ended while nobody watched, what waits, where the study stands
    const out = run(cli(entry, ["study", "open"]), ctx.cwd, 60_000);
    let text = out.stdout.trim();
    if (!text) return undefined;
    const detail = text.split("\n").find((line) => line.startsWith("study_position: "));
    const workspace = text.match(/^  workspace\s+(.+)$/m)?.[1];
    activeStudy = workspace;
    if (out.status === 0 && detail && workspace && !text.includes("STATUS_UPDATE_FAILED")) {
      const path = join(workspace, "STATUS.md");
      if (snapshot?.path === path && snapshot.detail === detail && existsSync(path)) {
        text = text.replace(detail, `study_position: unchanged; full evidence: ${JSON.stringify(path)}`);
      }
      snapshot = { path, detail };
    } else {
      snapshot = undefined;
    }
    return {
      message: {
        customType: `${SERVER}.study`,
        content: `Where the study stands, as the harness sees it before this turn:\n${text}`,
        display: true,
      },
    };
  });

  pi.on("before_provider_request", async (event, ctx) => {
    if (!activeStudy || !event.payload || typeof event.payload !== "object") return undefined;
    const payload = event.payload as { messages?: unknown; input?: unknown };
    const messages = Array.isArray(payload.messages) ? payload.messages : payload.input;
    if (!Array.isArray(messages)) return undefined;
    try {
      writeObservation(activeStudy, 'delivery-pi', { boundary: "pi.before_provider_request",
        captured_at: new Date().toISOString(), compaction: lastCompaction,
        request_messages: messages });
    } catch (error) {
      console.warn(`Model delivery capture failed: ${String(error)}`);
      if (ctx.hasUI) ctx.ui.notify(`Model delivery capture failed: ${String(error)}`, "warning");
    }
    return undefined;
  });

  pi.on('session_compact', async (event) => {
    lastCompaction = { reason: event.reason, willRetry: event.willRetry };
    snapshot = undefined;
  });

  pi.on('context', async (event) => {
    if (!activeStudy) return undefined;
    const references = [...(retained.get(activeStudy)?.values() ?? [])];
    if (!references.length) return undefined;
    const ids = [...new Set(references.flatMap((entry) => entry.finding_ids))];
    let location: string;
    try {
      const signature = stableJson(references);
      let index = indexes.get(activeStudy);
      if (index?.signature !== signature) {
        index = { signature, reference: writeObservation(activeStudy, 'retained-pi', { references }) };
        indexes.set(activeStudy, index);
      }
      location = `Full references: ${JSON.stringify(index.reference)}`;
    } catch (error) {
      console.warn(`Evidence reference index failed: ${String(error)}`);
      location = `Index unavailable; original observations remain in ${JSON.stringify(join(activeStudy, 'observations'))}`;
    }
    const text = `Evidence retained as historical/unresolved: ${references.length} observation references, ` +
      `${ids.length} finding IDs. ${ids.slice(0, 8).map((id) => id.slice(0, 100)).join(', ')}\n` + location;
    return { messages: [...event.messages, { role: 'user' as const,
      content: [{ type: 'text' as const, text }], timestamp: Date.now() }] };
  });

  // -- the gate
  pi.on("tool_call", async (event) => {
    if (event.toolName !== "bash") return undefined;
    const command = String((event.input as { command?: unknown }).command ?? "");
    if (SHELL_APPROVAL.test(command)) {
      return { block: true, reason: `a shell command is not the researcher's yes. ${TERMINAL_VERB}` };
    }
    return undefined;
  });

  // -- the approval a ready mandate opens once the model has told the researcher the plan and
  // ended its turn; the answer reaches the agent as the researcher's next message
  pi.on("tool_result", async (event, ctx) => {
    if (!event.toolName.startsWith(`mcp__${SERVER}__`)) return undefined;
    const result = observation(event.structuredContent) ?? observation({ content: event.content });
    if (event.toolName === TOOL("study_create") || event.toolName === TOOL("study_open")) {
      const path = result?.data?.workspace;
      activeStudy = !event.isError && result?.ok && typeof path === "string" && isAbsolute(path) && existsSync(path)
        ? path : undefined;
      snapshot = undefined;
    }
    if (activeStudy && result) {
      let entries = retained.get(activeStudy);
      if (!entries) {
        entries = new Map();
        retained.set(activeStudy, entries);
      }
      const complete = !result.detail?.omitted_fields?.length;
      const inputs = result.inputs;
      const identity = complete && event.input && Array.isArray(inputs) && inputs.length &&
        inputs.every((a) => typeof a.path === 'string' && /^[a-f0-9]{64}$/.test(a.sha256))
        ? createHash('sha256').update(stableJson([event.toolName, event.input,
          inputs.map((a) => [a.path, a.sha256]).sort()])).digest('hex') : undefined;
      const change: EvidenceChange = { study: activeStudy, remove: [] };
      if (identity && result.ok && !event.isError && !result.error) {
        change.recheck = { tool_call_id: event.toolCallId,
          source_event: result.provenance_id, identity };
        for (const [key, previous] of entries) {
          if (previous.identity === identity) {
            entries.delete(key);
            change.remove.push(key);
          }
        }
      }
      const ids = (result.findings ?? []).map((finding) => finding.id).filter(Boolean);
      if (result.error?.code) ids.push(result.error.code);
      const detail = result.detail;
      if (detail?.path && detail.sha256) {
        change.add = { tool: event.toolName, identity, finding_ids: ids, detail };
        entries.set(detail.path, change.add);
      }
      if (change.remove.length || change.add) {
        try { pi.appendEntry('myrmidon.evidence', change); }
        catch (error) { console.warn(`Evidence session persistence failed: ${String(error)}`); }
      }
    }
    if (event.toolName === MANDATE_TOOL && !event.isError && ctx.hasUI) {
      approvalDue = mandateReady(event.content, event.structuredContent);
    }
    refreshStatus(ctx);
    return undefined;
  });

  pi.on("agent_settled", async (event, ctx) => {
    if (event.aborted) approvalDue = false;  // Esc: the researcher asks with /approve
    if (!approvalDue || dialogOpen || !ctx.hasUI) return;
    approvalDue = false;
    dialogOpen = true;
    const outcome = await approveInChat(pi, ctx).finally(() => { dialogOpen = false; });
    refreshStatus(ctx, true);
    pi.sendMessage({
      customType: `${SERVER}.approval`,
      content: `The researcher answered in the approval dialog: ${outcome.reason}`,
      display: true,
    }, { triggerTurn: true });
  });

  // -- the views
  pi.registerCommand("status", {
    description: "where the study stands: the mandate, the jobs, what waits on you",
    handler: async (_args, ctx) => show(ctx, ["status"]),
  });
  pi.registerCommand("plan", {
    description: "this study's mandate and its trace: what it set out to do and what it did",
    handler: async (_args, ctx) => show(ctx, ["plan", "show"]),
  });
  pi.registerCommand("inbox", {
    description: "the questions that wait on you, with their options",
    handler: async (_args, ctx) => show(ctx, ["inbox"]),
  });
  pi.registerCommand("answer", {
    description: "answer a parked question: /answer ID OPTION",
    handler: async (args, ctx) => {
      const parts = args.trim().split(/\s+/).filter(Boolean);
      if (parts.length !== 2) {
        ctx.ui.notify("usage: /answer ID OPTION (the ids are in /inbox)", "warning");
        return;
      }
      show(ctx, ["answer", ...parts]);
    },
  });
  pi.registerCommand("approve", {
    description: "read this study's mandate and approve it — the dialog a ready mandate opens",
    handler: async (_args, ctx) => {
      if (dialogOpen) {
        ctx.ui.notify("the approval dialog is open: answer it there", "info");
        return;
      }
      approvalDue = false;
      dialogOpen = true;
      const outcome = await approveInChat(pi, ctx).finally(() => { dialogOpen = false; });
      if (outcome.approved) {
        // the researcher's yes reaches the agent waiting on it, as their typed answer would
        pi.sendMessage({ customType: `${SERVER}.approval`, content: outcome.reason, display: true },
          { triggerTurn: true });
      } else {
        ctx.ui.notify(outcome.reason.split("\n")[0], "warning");
      }
      refreshStatus(ctx, true);
    },
  });
}
