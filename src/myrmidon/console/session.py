"""Read a session's limits from the counters that enforce them."""

import json
import sqlite3
from dataclasses import dataclass, replace
from types import MappingProxyType

from myrmidon.console.contract import Action, Cost, Out, Thing
from myrmidon.core.access import SessionPolicy, visible
from myrmidon.core.mandate import read_mandate
from myrmidon.core.tool import CALL_RESTRICTED, ToolContext
from myrmidon.core.validation import decide
from myrmidon.core.workspace import MANDATE_FILE
from myrmidon.execution.gate import bookable_core_h
from myrmidon.execution.jobs import billed_core_h, existing_jobstore
from myrmidon.orchestration.study import summarize, summarize_session


def opening(limits, total: int, stop_limit: int) -> str:
    return (f"Each request allows {limits['turns'].limit} turns, "
            f"{limits['wall_s'].limit:g} seconds, {limits['once'].limit} tokens counted once, "
            f"{limits['billed'].limit} billed.\n"
            f"Across all roles and resumes, {limits['spend'].limit} of {total} "
            "billed tokens remain.\n"
            f"After {stop_limit} consecutive requests end at an episode limit, "
            "the study waits for the researcher.")


@dataclass(frozen=True)
class Limit:
    """One enforced counter. An unknown hold or enclosing allowance leaves no known balance."""

    limit: int | float | None = None
    used: int | float | None = None
    held: int | None = 0
    bound: "Limit | None" = None

    @property
    def unspent(self):
        if self.limit is None or self.used is None:
            return None
        return max(0, self.limit - self.used)

    @property
    def left(self):
        unspent = self.unspent
        if unspent is None or self.held is None:
            return None
        available = max(0, unspent - self.held)
        if self.bound is None:
            return available
        cap = self.bound.left
        return min(available, cap) if cap is not None else None


def _published(config, usage):
    """The relay publishes settled usage and raised limits, without reservations."""
    try:
        record = json.loads(usage.read_text())
    except (OSError, ValueError):
        record = {}
    if not isinstance(record, dict):
        record = {}
    record = {k: v for k, v in record.items() if type(v) is int and v >= 0}
    return MappingProxyType({
        "turns": Limit(), "wall_s": Limit(), "once": Limit(),
        "billed": Limit(record.get("limit"), record.get("tokens"), held=None),
        "uncached": Limit(record.get("uncached_limit"), record.get("uncached_tokens")),
        "stall": Limit(config.max_stall_turns),
        "repeated_refusals": Limit(config.max_repeated_refusals),
    })


def _view(route, key, counter):
    row = dict(limit=counter.limit, used=counter.used, left=counter.left)
    if key == "billed":
        if route == "client":
            row.update(held=counter.held, unspent=counter.unspent)
        elif route in ("native", "workflow") and counter.limit is None:
            row.update(limit="not applicable", left="not applicable")
    return MappingProxyType({k: v if v is not None else "unknown" for k, v in row.items()})


def approval_visible(ctx: ToolContext) -> bool:
    """Check every pin before entering a reader that verifies the entire digest."""
    ws = ctx.workspace
    if ws is None:
        return True
    policy = SessionPolicy.of(ctx)
    own = SessionPolicy(study=ws.root)
    record = ws.root / MANDATE_FILE
    if not visible(own, record) or not visible(policy, record):
        return False
    mandate = read_mandate(ws)
    for pin in mandate.system_pins if mandate else ():
        path = ws.resolve(pin.path)
        if not visible(policy, path):
            return False
        if path.is_relative_to(ws.root) and not visible(own, path):
            return False
    return True


def _activity(ctx):
    if summarize_session.step.name in CALL_RESTRICTED.get():
        return {}
    if ctx.workspace is None or not approval_visible(ctx):
        return dict.fromkeys(("calls", "refusals", "booked", "settled"), "unknown")
    summary = summarize(ctx.workspace, compute=ctx.config.compute, poll_usage=False)
    return {"calls": {tool.tool: tool.calls for tool in summary.tools},
            "refusals": summary.gate_refusals, "booked": summary.core_h_submitted,
            "settled": summary.core_h_consumed if summary.core_h_consumed is not None
            else "unknown"}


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

    def snapshot(context, out=None):
        if route == "client":
            limits = relay.limits() if relay is not None else _published(config, usage)
        elif route == "workflow":
            limits = workflow.limits(loop, episode, started)
        elif route == "native":
            limits = loop.limits(episode, started)
        else:
            limits = dict.fromkeys(meanings, Limit())
        try:
            unread = out and any(f.id == "STUDY_VIEW_FAILED" for f in out.findings)
            core_h = ("unknown" if unread or not approval_visible(context)
                      else bookable_core_h(context))
        except sqlite3.DatabaseError:
            core_h = "unknown"
        return MappingProxyType({
            "ceilings": MappingProxyType({key: _view(route, key, counter)
                                          for key, counter in limits.items()}),
            "bookable": core_h if core_h is not None else "not applicable",
        })

    def show(_) -> Out:
        values = {**snapshot(ctx), "sandbox": ctx.config.sandbox.mode, **_activity(ctx)}
        if route == "unknown":
            values["configured"] = config.model_dump(exclude={"max_cores", "max_minutes"})
        return Out(values=values, units={"booked": "core-h", "settled": "core-h",
                                         "bookable": "core-h", "wall_s": "s"})

    def cost(verb, out):
        decision = decide(list(out.findings))
        context = replace(ctx, backend=None) if decision.blocking else ctx
        usage = (out.values if verb == "show" and "ceilings" in out.values
                 else snapshot(context, out))
        limits = usage["ceilings"]
        keys = ("billed", "uncached") if route == "client" else (
            "once", "billed", "workflow", "spend", "uncached")
        left = {key: limits[key]["left"] for key in keys if key in limits}
        spent = 0
        if verb == "do" and (job_id := out.values.get("job_id")):
            store = existing_jobstore(ctx.workspace)
            billed = billed_core_h(store, store.get(job_id), context.backend, ctx.config.compute,
                                   settle=False)
            spent = billed if billed is not None else "unknown"
        return Cost(core_h_spent=spent, core_h_left=usage["bookable"], tokens_spent=0,
                    tokens_left=left)

    return Thing("session", {
        "show": Action("Show limits, usage and activity since the study opened.", show,
                       valid={}, refused={"limit": 1}),
    }, state={"route": route}, ctx=ctx, read_cost=cost, details={"ceilings": meanings})
