"""Read a session's limits from the counters that enforce them."""

import json
from time import monotonic

from myrmidon.console.contract import VERBS, Action, Cost, Out, Thing
from myrmidon.core import mandate
from myrmidon.core.tool import ToolContext
from myrmidon.execution.accounting import remaining_core_h
from myrmidon.execution.gate import _allowance
from myrmidon.execution.jobs import approval_spend
from myrmidon.orchestration.study import summarize


def opening(lead, stop_limit: int) -> str:
    return (f"Each request allows {lead.max_turns} turns, {lead.wall_clock_s:g} seconds, "
            f"{lead.token_budget} tokens counted once, {lead.billed_budget} billed.\n"
            f"Across all roles and resumes, {lead.spend_limit} of "
            f"{lead.ctx.config.session.max_tokens} billed tokens remain.\n"
            f"After {stop_limit} consecutive requests end at an episode limit, "
            "the study waits for the researcher.")


def _counter(limit=None, used=None):
    left = "unknown"
    if limit is not None and used is not None:
        left = max(0, limit - used)
    return {"limit": limit if limit is not None else "unknown",
            "used": used if used is not None else "unknown", "left": left}


def _client(config, relay, usage):
    if relay is not None:
        ceiling = relay.ceiling
        with ceiling.lock:
            held = ceiling.held
            billed = _counter(ceiling.limit, ceiling.used)
            uncached = _counter(ceiling.uncached_limit, ceiling.uncached_used)
        with relay._lock:
            stalled = relay._turns if relay._advanced else None
        config = relay
    else:
        # The relay publishes settled usage and raised limits, but no reservations.
        try:
            record = json.loads(usage.read_text())
        except (OSError, ValueError):
            record = {}
        if not isinstance(record, dict):
            record = {}
        record = {k: v for k, v in record.items() if type(v) is int and v >= 0}
        held = stalled = None
        billed = _counter(record.get("limit"), record.get("tokens"))
        uncached = _counter(record.get("uncached_limit"), record.get("uncached_tokens"))
    billed["unspent"] = billed["left"]
    billed["held"] = held if held is not None else "unknown"
    billed["left"] = max(0, billed["unspent"] - held) if held is not None else "unknown"
    return {"turns": _counter(), "wall_s": _counter(), "once": _counter(),
            "billed": billed, "uncached": uncached,
            "stall": _counter(config.max_stall_turns, stalled),
            "repeated_refusals": _counter(config.max_repeated_refusals)}


def _native(loop, episode, started, workflow):
    known = episode is not None and episode.tokens_known
    billed = episode.prompt_tokens + episode.completion_tokens if known else None
    elapsed = monotonic() - started if started is not None else None
    if elapsed is None and episode and episode.wall_s:
        elapsed = episode.wall_s
    limits = {
        "turns": _counter(loop.max_turns, episode.n_turns if episode else None),
        "wall_s": _counter(loop.wall_clock_s, elapsed),
        "once": _counter(loop.token_budget, episode.new_tokens if known else None),
        "billed": _counter(loop.billed_budget, billed),
    }
    if loop.billed_budget is None:
        limits["billed"].update(limit="not applicable", left="not applicable")
    if workflow is not None:
        limits["workflow"] = _counter(loop.ctx.config.session.max_tokens,
                                      workflow.tokens_used(loop.transcript_dir))
        if loop.tool_profile not in ("operator", "critic"):
            stops = (len(workflow.allowance_stops(loop.transcript.events()))
                     if loop.transcript else None)
            limits["consecutive_stops"] = _counter(workflow.MAX_ALLOWANCE_STOPS, stops)
    elif loop.spend_limit is not None:
        limits["spend"] = _counter(loop.spend_limit, billed)
    return limits


def _activity(ctx):
    if ctx.workspace is None:
        return dict.fromkeys(("calls", "refusals", "booked", "settled"), "unknown")
    summary = summarize(ctx.workspace, compute=ctx.config.compute, poll_usage=False)
    return {"calls": {tool.tool: tool.calls for tool in summary.tools},
            "refusals": summary.gate_refusals, "booked": summary.core_h_submitted,
            "settled": summary.core_h_consumed if summary.core_h_consumed is not None
            else "unknown"}


def _compute_left(ctx):
    if ctx.workspace is None:
        return "not applicable"
    approval = mandate.holding(ctx.workspace) or _allowance(ctx)
    if approval is None:
        return "not applicable"
    spent = approval_spend(ctx.workspace, approval, None, ctx.config.compute)
    return remaining_core_h(approval.ceiling_core_h, [spent.total])


def _meaning(counts, configured, reached):
    return {"counts": counts, "configured": configured, "reached": reached}


_CLOSE = "The episode closes with a final answer without tools."
_PAUSE = "The relay pauses until the researcher resumes it."
_MEANINGS = {
    "turns": _meaning("Model replies in this episode", "max_turns (--max-turns)", _CLOSE),
    "wall_s": _meaning("Elapsed seconds including tools", "wall_clock_s",
                       "The episode stops before another call."),
    "once": _meaning("New prompt tokens and each completion", "token_budget or "
                     "[session] max_episode_tokens", _CLOSE),
    "billed": _meaning("Every full prompt and completion", "billed_budget or "
                       "[session] max_episode_billed", _CLOSE),
    "spend": _meaning("Billed tokens since the episode began", "spend_limit",
                      "The loop stops before another call."),
    "workflow": _meaning("Billed tokens across all roles and resumes", "[session] max_tokens",
                         "The workflow waits for the researcher."),
    "consecutive_stops": _meaning("Successive lead requests ending at an episode limit",
                                  "MAX_ALLOWANCE_STOPS", "The study waits for the researcher."),
    "uncached": _meaning("Uncached input and all output", "[session] max_uncached_tokens", _PAUSE),
    "stall": _meaning("Requests without study progress or an active job",
                      "[session] max_stall_turns", _PAUSE),
    "repeated_refusals": _meaning("Turns refused for the same reason since progress or resume",
                                  "[session] max_repeated_refusals", _PAUSE),
}


def session(ctx: ToolContext, *, loop=None, episode=None, started=None, workflow=None,
            relay=None, usage=None) -> Thing:
    """Read the live episode, its monotonic start and the workflow module's counters,
    or the client relay and its published usage when it runs in another process.
    """
    config = ctx.config.session
    meanings = _MEANINGS.copy()
    if relay is not None or usage is not None:
        route = "client"
        meanings["billed"] = _meaning("All input and output, with in-flight holds reserved",
                                      "[session] max_tokens", _PAUSE)
    elif loop is not None:
        route = "workflow" if workflow else "native"
    else:
        route = "unknown"

    def ceilings():
        if route == "client":
            return _client(config, relay, usage)
        if loop is not None:
            return _native(loop, episode, started, workflow)
        return {name: _counter() for name in meanings}

    def show(_) -> Out:
        values = {"ceilings": ceilings(), "sandbox": ctx.config.sandbox.mode, **_activity(ctx)}
        if route == "unknown":
            values["configured"] = config.model_dump(exclude={"max_cores", "max_minutes"})
        return Out(values=values, units={"booked": "core-h", "settled": "core-h",
                                         "wall_s": "s"})

    def cost(verb, out):
        limits = out.values["ceilings"] if verb == "show" and not out.findings else ceilings()
        keys = ("billed", "uncached") if route == "client" else (
            "once", "billed", "workflow", "spend", "uncached")
        left = {key: limits[key]["left"] for key in keys if key in limits}
        return Cost(core_h_spent=0, core_h_left=_compute_left(ctx), tokens_spent=0,
                    tokens_left=left)

    return Thing("session", {
        "show": Action("Show limits, usage and activity since the study opened.", show,
                       valid={}, refused={"limit": 1}),
        **dict.fromkeys(VERBS - {"show", "describe"}, "Session accounting is read-only."),
    }, state={"route": route}, ctx=ctx, read_cost=cost, details={"ceilings": meanings})
