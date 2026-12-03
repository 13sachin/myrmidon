/**
 * Myrmidon's presence inside Pi: harness code beside the person.
 *
 * Through MCP the harness only ever hears tool calls, which are the model's. What is the
 * person's, or the harness's own to check, happens here, in Pi's process:
 *
 * - the approval: when `mandate_write` returns a mandate that is ready, the person is asked
 *   in the chat, and their yes goes to the session's server on the person's channel with
 *   the session's secret, bound to the digest shown and a challenge used once; the model's
 *   shell holds no secret. Without a UI (`pi -p`) it fails closed and names the terminal
 *   verb;
 * - the look before each user turn: where the study stands, as model context, and the
 *   study's one-line state in the footer;
 * - the evidence a compaction would lose: the findings and shortened results still open,
 *   said once as a message of the session after each compaction, never rewritten into the
 *   messages of a turn (the provider's prompt cache holds them as they were sent);
 * - the views: /status, /plan, /inbox, /approve, /answer; and /tokens, the person's raise of
 *   the session's token ceiling at the relay;
 * - the provider: every endpoint in endpoints.toml, registered at load at the session's
 *   relay, which holds the keys outside the sandbox; the client holds the session's token.
 *
 * The extension holds no logic about mandates or findings and runs no harness command: the
 * session's server, outside the sandbox, renders, records and checks.
 */

import { createHash, randomUUID } from "node:crypto";
import { closeSync, existsSync, readFileSync, mkdirSync, writeFileSync, linkSync, unlinkSync, realpathSync } from "node:fs";
import { createConnection } from "node:net";
import { basename, join, relative, isAbsolute } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";

const SERVER = "myrmidon";
const TOOL = (name: string) => `mcp__${SERVER}__${name}`;
const MANDATE_TOOL = TOOL("mandate_write");
/** How often the footer may ask the harness for the study's state. */
const STATUS_EVERY_MS = 10_000;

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
  endpoints: {
    name: string;
    api?: "openai-completions" | "anthropic-messages";
    context_window?: number | null;
    max_output_tokens?: number | null;
    vision?: boolean;
    models: string[];
  }[];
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

/** The session's secret, read once from the descriptor the launcher handed the client and
 *  closed at once: it never enters the environment, a file, or a child of this process. */
function personSecret(): string {
  const fd = Number(process.env.MYRMIDON_PERSON_FD);
  if (!Number.isInteger(fd) || fd < 3) return "";
  try {
    return readFileSync(fd, "utf8").trim();
  } catch {
    return "";
  } finally {
    try { closeSync(fd); } catch { /* read already, or never ours */ }
  }
}
const SECRET = personSecret();

interface Answer { ok: boolean; status?: number; stdout?: string; stderr?: string;
  code?: string; message?: string; challenge?: string }

/** One of the person's acts, on the person's channel the session's server holds outside the
 *  sandbox (server/mcp_server.py PersonChannel): a view, the approval view, the approval. */
function person(request: Record<string, unknown>, timeout = 600_000): Promise<Answer> {
  const port = Number(process.env.MYRMIDON_PERSON_PORT);
  if (!port || !SECRET) {
    return Promise.resolve({ ok: false, code: "NO_PERSON_CHANNEL",
      message: "this session was not started by `myrmidon`: the person's channel is absent" });
  }
  return new Promise((resolve) => {
    let text = "";
    const socket = createConnection({ host: "127.0.0.1", port },
      () => socket.write(JSON.stringify({ ...request, secret: SECRET }) + "\n"));
    socket.setTimeout(timeout, () => socket.destroy(new Error("the harness did not answer")));
    socket.on("data", (chunk) => { text += chunk.toString("utf8"); });
    socket.on("end", () => {
      try { resolve(JSON.parse(text)); } catch { resolve({ ok: false, message: text.slice(0, 2000) }); }
    });
    socket.on("error", (error) => resolve({ ok: false, code: "NO_PERSON_CHANNEL", message: String(error) }));
  });
}

/** A view the person asked for: the harness's own rendering, run outside the sandbox. */
async function view(argv: string[]): Promise<{ status: number; stdout: string; stderr: string }> {
  const out = await person({ act: "view", argv });
  return { status: out.ok ? 0 : (out.status ?? 1), stdout: out.stdout ?? "",
    stderr: out.stderr ?? out.message ?? "" };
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
  if (!ctx.hasUI) {
    // print and JSON modes: nobody can be asked, so the gate fails closed
    return { approved: false, reason: `nobody is at the keyboard in this mode. ${TERMINAL_VERB}` };
  }
  const answer = await person({ act: "approval" });
  if (answer.code === "NO_PERSON_CHANNEL") {
    return { approved: false, reason: `${answer.message}; ${TERMINAL_VERB}` };
  }
  const shown = { status: answer.ok ? 0 : 1, stdout: answer.stdout ?? "", stderr: answer.stderr ?? answer.message ?? "" };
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
  const recorded = await person({ act: "approve", study: view.study, digest: view.digest,
    challenge: answer.challenge });
  const done = { status: recorded.ok ? 0 : 1, stdout: recorded.stdout ?? "",
    stderr: recorded.stderr ?? recorded.message ?? "" };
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
  findings?: { id: string; severity?: string }[];
  error?: { code?: string };
  detail?: EvidenceReference;
}

function stableJson(value: unknown): string {
  return JSON.stringify(value, (_key, item) => item && typeof item === "object" && !Array.isArray(item)
    ? Object.fromEntries(Object.entries(item).sort(([a], [b]) => a.localeCompare(b))) : item);
}

/** Record a capture as `<study>/observations/<prefix>-<uuid>.json`. Through the session's relay,
 *  which writes it outside the sandbox (the studies root is read-only inside), else here. Its
 *  path is relative to the study, where the study's file tools read it. */
async function writeObservation(study: string, prefix: string, payload: unknown): Promise<EvidenceReference> {
  const text = JSON.stringify(payload, null, 2);
  const relay = relayView();
  if (relay?.token) {
    const answer = await fetch(`${relay.base}/_myrmidon/observation`, { method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${relay.token}` },
      body: JSON.stringify({ study, kind: prefix, text }) });
    if (!answer.ok) throw new Error(`the relay refused the observation (${answer.status}): ${await answer.text()}`);
    const written = await answer.json() as EvidenceReference;
    return { ...written, path: join("observations", basename(written.path)) };
  }
  const directory = join(study, "observations");
  mkdirSync(directory, { recursive: true });
  const within = relative(realpathSync(study), realpathSync(directory));
  if (within.startsWith("..") || isAbsolute(within)) throw new Error("delivery directory outside study");
  const id = randomUUID();
  const temporary = join(directory, `.delivery-${id}`);
  const path = join(directory, `${prefix}-${id}.json`);
  try {
    writeFileSync(temporary, text, { encoding: "utf8", flag: "wx" });
    linkSync(temporary, path);
  } finally {
    try { if (existsSync(temporary)) unlinkSync(temporary); }
    catch (error) { console.warn(`Model delivery capture cleanup failed: ${String(error)}`); }
  }
  return { path: relative(study, path), sha256: createHash("sha256").update(text).digest("hex") };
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
  // the study and digest of the messages last captured: a request retried with the same
  // messages is one delivery, written once
  let lastDelivery: { study: string; digest: string } | undefined;
  let lastCompaction: { reason: string; willRetry: boolean } | undefined;
  // a compaction whose retained evidence the session has not yet been told
  let compactionPending = false;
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
      api: ep.api ?? "openai-completions",
      models: ep.models.map((id) => ({
        id,
        name: id,
        reasoning: false,
        input: ep.vision === false ? ["text"] : ["text", "image"],
        contextWindow: ep.context_window ?? 128_000,
        maxTokens: ep.max_output_tokens ?? 32_768,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      })),
    });
  }

  const refreshStatus = (ctx: ExtensionContext, force = false) => {
    if (!ctx.hasUI) return;
    const now = Date.now();
    if (!force && now - statusAt < STATUS_EVERY_MS) return;
    statusAt = now;
    void view(["statusline"]).then((out) => {
      if (out.status === 0 && out.stdout.trim()) ctx.ui.setStatus(SERVER, out.stdout.trim());
    });
  };

  const show = async (ctx: ExtensionContext, command: string[]) => {
    const out = await view(command);
    const text = (out.stdout + (out.status === 0 ? "" : "\n" + out.stderr)).trim() || "(nothing)";
    pi.sendMessage({ customType: `${SERVER}.${command[0]}`, content: text, display: true });
  };

  // -- the evidence a compaction left out of the model's view: said once after it, as a
  // message of the session, so every turn's request keeps the messages it was sent before
  const deliverRetained = async () => {
    if (!compactionPending || !activeStudy) return;
    compactionPending = false;
    const references = [...(retained.get(activeStudy)?.values() ?? [])];
    if (!references.length) return;
    const ids = [...new Set(references.flatMap((entry) => entry.finding_ids))];
    let location: string;
    try {
      const signature = stableJson(references);
      let index = indexes.get(activeStudy);
      if (index?.signature !== signature) {
        index = { signature, reference: await writeObservation(activeStudy, 'retained-pi', { references }) };
        indexes.set(activeStudy, index);
      }
      location = `Full references: ${JSON.stringify(index.reference)}`;
    } catch (error) {
      console.warn(`Evidence reference index failed: ${String(error)}`);
      location = `Index unavailable; original observations remain in "observations"`;
    }
    const text = `Evidence retained as historical/unresolved: ${references.length} observation references, ` +
      `${ids.length} finding IDs. ${ids.slice(0, 8).map((id) => id.slice(0, 100)).join(', ')}\n` + location;
    pi.sendMessage({ customType: `${SERVER}.retained`, content: text, display: false },
      { triggerTurn: false });
  };

  // -- the session: the footer at start, reconciliation at each user turn boundary
  pi.on("session_start", async (_event, ctx) => {
    snapshot = undefined;
    activeStudy = undefined;
    lastCompaction = undefined;
    compactionPending = false;
    retained.clear();
    indexes.clear();
    lastDelivery = undefined;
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
    // `study open`: what ended while nobody watched, what waits, where the study stands
    const out = await view(["study", "open"]);
    let text = out.stdout.trim();
    if (!text) return undefined;
    const detail = text.split("\n").find((line) => line.startsWith("study_position: "));
    const workspace = text.match(/^  workspace\s+(.+)$/m)?.[1];
    activeStudy = workspace;
    if (out.status === 0 && detail && workspace && !text.includes("STATUS_UPDATE_FAILED")) {
      const path = join(workspace, "STATUS.md");
      if (snapshot?.path === path && snapshot.detail === detail && existsSync(path)) {
        text = text.replace(detail, `study_position: unchanged; full evidence: ${JSON.stringify(relative(workspace, path))}`);
      }
      snapshot = { path, detail };
    } else {
      snapshot = undefined;
    }
    await deliverRetained();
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
    const digest = createHash("sha256").update(stableJson(messages)).digest("hex");
    // after a compaction every request is kept: its capture says what the compaction left
    if (!lastCompaction && lastDelivery?.study === activeStudy && lastDelivery.digest === digest) {
      return undefined;
    }
    try {
      await writeObservation(activeStudy, 'delivery-pi', { boundary: "pi.before_provider_request",
        captured_at: new Date().toISOString(), compaction: lastCompaction,
        request_messages: messages });
      lastDelivery = { study: activeStudy, digest };
    } catch (error) {
      console.warn(`Model delivery capture failed: ${String(error)}`);
      if (ctx.hasUI) ctx.ui.notify(`Model delivery capture failed: ${String(error)}`, "warning");
    }
    return undefined;
  });

  pi.on('session_compact', async (event) => {
    lastCompaction = { reason: event.reason, willRetry: event.willRetry };
    snapshot = undefined;
    compactionPending = true;
    await deliverRetained();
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
      const ids = (result.findings ?? [])
        .filter((finding) => finding.severity !== "info")
        .map((finding) => finding.id)
        .filter(Boolean);
      if (result.error?.code) ids.push(result.error.code);
      const detail = result.detail;
      if (detail?.path && detail.sha256 && (ids.length || detail.omitted_fields?.length)) {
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
      await show(ctx, ["answer", ...parts]);
    },
  });
  pi.registerCommand("tokens", {
    description: "resume a session the relay stopped, raising its model-token ceiling to N and "
      + "its uncached-token ceiling to UNCACHED_N when given: /tokens [N [UNCACHED_N]]",
    handler: async (args, ctx) => {
      const limits = args.trim().split(/\s+/).filter(Boolean).map(Number);
      if (!relay || !SECRET || limits.length > 2 || limits.some((n) => !Number.isInteger(n) || n <= 0)) {
        ctx.ui.notify("usage: /tokens [N [UNCACHED_N]], in a session `myrmidon` started (the relay's ceilings)", "warning");
        return;
      }
      const [max_tokens, max_uncached_tokens] = limits;
      const answer = await fetch(`${relay.base}/_ceiling`, { method: "POST",
        headers: { "Content-Type": "application/json", "X-Myrmidon-Person": SECRET },
        body: JSON.stringify({ max_tokens, max_uncached_tokens }) }).then((r) => r.json()).catch((e) => ({ error: String(e) }));
      ctx.ui.notify(answer.max_tokens
        ? `the session's token ceiling is ${answer.max_tokens}, ${answer.max_uncached_tokens} of them uncached; the relay's circuits are closed`
        : `the session was not resumed: ${JSON.stringify(answer).slice(0, 300)}`, answer.max_tokens ? "info" : "warning");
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
