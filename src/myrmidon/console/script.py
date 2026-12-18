"""Inspect a script request or run it through the recorded step."""

from typing import ClassVar

from myrmidon.console.contract import Action, Out, Thing
from myrmidon.console.session import session
from myrmidon.core.tool import Refused, ToolContext, no_study
from myrmidon.core.validation import Precondition, decide
from myrmidon.execution.jobs import billed_core_h, existing_jobstore
from myrmidon.execution.scripts import (
    ScriptRequest,
    preview_script,
    run_script,
    script_conventions,
    script_gate,
)


class Program(ScriptRequest, extra="forbid"):
    """The verb selects preview or execution."""

    preview: ClassVar[bool] = False


def _state(ctx):
    """The most recent script call and the job it booked, as last recorded."""
    ws = ctx.workspace
    latest = None
    if ws:
        for event in ws.ledger.events():
            if event.tool == run_script.step.name:
                latest = event
    store = existing_jobstore(ws) if latest else None
    job = next((r for r in store.list() if r.meta.get("event_id") == latest.event_id),
               None) if store else None
    return dict(study=str(ws.root) if ws else None, event=latest.event_id if latest else None,
                ok=latest.ok if latest else None, job_id=job.job_id if job else None,
                job=job.state.value if job else None)


def _findings(args, findings):
    """Keep the gate's condition, including whose approval it requires."""
    for finding in findings:
        if finding.kind == "info" or (finding.means and finding.suggestion
                                      and "expected" in finding.details):
            yield finding
            continue
        needs = finding.needs or []
        received = {key: getattr(args, key) for key in needs if hasattr(args, key)}
        person = finding.kind == "warn"
        suggestion = finding.suggestion or (
            f"Correct {' or '.join(needs)} and check again." if needs else
            "Inspect the recorded error and check the script before retrying.")
        means = ("The researcher must authorize this booking." if person else
                 "The requested script could not run as declared.")
        details = dict(received=received or args.resources().model_dump(),
                       expected="researcher approval" if person else
                       finding.suggestion or finding.message)
        yield finding.model_copy(update=dict(
            means=finding.means or means, suggestion=suggestion,
            details={**details, **finding.details}))


def _out(args, observation):
    values = observation.model_dump(mode="json", exclude_none=True,
                                    exclude={"summary", "findings", "artifacts"})
    findings = list(observation.findings)
    error = observation.error
    if error and not any(f.id == error.code for f in findings):
        findings.insert(0, Precondition(id=error.code, message=error.message,
                                         suggestion=error.hint or None))
    return Out(values=values, messages=(observation.summary,),
               units={"core_h_estimate": "core-h", "wall_s": "s"},
               files=tuple(a.path for a in observation.artifacts),
               findings=tuple(_findings(args, findings)))


def script(ctx: ToolContext, **counters) -> Thing:
    """Check and price a program against the current study and session."""
    accounting = session(ctx, **counters)

    def check(args, input_indices=None):
        if ctx.workspace is None:
            return _out(args, no_study(run_script.step.name))
        findings, checked = script_gate(ctx, args, complete=True, input_indices=input_indices)
        return Out(values={"checked": checked}, findings=tuple(_findings(args, findings)))

    def partial(arguments, issues):
        # Check independent declarations even when some fields could not be read.
        bad = {issue["loc"] for issue in issues}
        given = {}
        indices = None
        for key, value in arguments.items():
            if (key,) in bad or key not in Program.model_fields:
                continue
            if isinstance(value, list):
                kept = [i for i in range(len(value)) if (key, i) not in bad]
                if key == "inputs":
                    indices = kept
                given[key] = [value[i] for i in kept]
            elif not any(path[0] == key for path in bad):
                given[key] = value
        args = Program.model_validate(given, strict=True, extra="forbid").sized(ctx)
        return tuple(f for f in check(args, indices).findings
                     if not (f.details.get("convention") and
                             any((key,) in bad for key in f.needs or ())))

    def preview(args):
        if ctx.workspace is None:
            return _out(args, no_study(run_script.step.name))
        try:
            values, findings = preview_script(ctx, ScriptRequest(**args.model_dump()))
        except Refused as exc:
            values, findings = {}, exc.findings
        decision = decide(findings, person=bool(ctx.person))
        values.update(allowed=decision.allowed, accepted=decision.approved)
        shown = [*decision.blocking, *decision.unapproved, *decision.advisory]
        return Out(values=values, units={"core_h_estimate": "core-h", "walltime_min": "min"},
                   findings=tuple(_findings(args, shown)))

    def run(args):
        return _out(args, run_script(ctx, ScriptRequest(**args.model_dump())))

    def cost(verb, out):
        balance = accounting.read_cost(verb, out)
        if verb == "do" and (job_id := out.values.get("job_id")):
            store = existing_jobstore(ctx.workspace)
            billed = billed_core_h(store, store.get(job_id), ctx.backend, ctx.config.compute,
                                   settle=False)
            balance.core_h_spent = billed if billed is not None else "unknown"
        return balance

    valid = {"code": "print('done')"}
    refused = {"kind": "glue", "code": "pass"}
    return Thing("script", {
        "check": Action("Check declarations, paths and Python syntax without running.",
                        check, Program, valid=valid, refused=refused, partial=partial),
        "preview": Action("Show the command, placement, price and booking under current approval.",
                          preview, Program, valid=valid, refused=refused),
        "do": Action("Run the program and record the call, inputs and outputs.",
                     run, Program, valid=valid, refused=refused),
        "show": "A program is supplied with each call. Preview it to see the command.",
        "diff": "A call takes one program. Preview each version separately.",
        "explain": "Describe lists the declarations. Preview explains placement and price.",
        "try": "Executing a script can write files or book a job. Check it without running.",
    }, state={}, ctx=ctx, read_state=lambda: _state(ctx), read_cost=cost,
        details=lambda: script_conventions(ctx))
