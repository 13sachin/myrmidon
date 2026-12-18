"""Inspect a script request or run it through the recorded step."""

from typing import ClassVar

from myrmidon.console.contract import Action, Out, Thing
from myrmidon.console.session import approval_visible, session
from myrmidon.core.tool import Refused, ToolContext, no_study
from myrmidon.core.validation import Precondition, decide
from myrmidon.execution.jobs import existing_jobstore
from myrmidon.execution.scripts import (
    ScriptRequest,
    check_script,
    preview_script,
    run_script,
    script_conventions,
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
    return dict(study="." if ws else None, event=latest.event_id if latest else None,
                ok=latest.ok if latest else None, job_id=job.job_id if job else None,
                job=job.state.value if job else None)


def _out(observation):
    if observation.failure == "raised":
        return Out.raised("script", observation.error.code, provenance_id=observation.provenance_id)
    values = observation.model_dump(mode="json", exclude_none=True,
                                    exclude={"summary", "findings", "artifacts"})
    if not observation.ok:
        values["failure"] = observation.failure
    findings = list(observation.findings)
    error = observation.error
    if error and not any(f.id == error.code for f in findings):
        findings.insert(0, Precondition(id=error.code, message=error.message,
                                         suggestion=error.hint or None))
    return Out(values=values, messages=(observation.summary,),
               units={"core_h_estimate": "core-h", "wall_s": "s"},
               files=tuple(a.path for a in observation.artifacts),
               findings=tuple(findings))


def script(ctx: ToolContext, **counters) -> Thing:
    """Check and price a program against the current study and session."""
    accounting = session(ctx, **counters)

    def request(args):
        if not approval_visible(ctx):
            raise Refused([Precondition(
                id="FILE_SEALED", message="The session cannot verify the approval inputs.",
                suggestion="Ask the researcher to review access to the pinned inputs.")])
        return ScriptRequest(**args.model_dump())

    def check(args, input_indices=None, *, poll=True):
        if ctx.workspace is None:
            return _out(no_study(run_script.step.name))
        findings, checked = check_script(ctx, request(args), input_indices, poll=poll)
        decision = decide(findings, person=bool(ctx.person))
        return Out(values={"checked": checked, "accepted": decision.approved},
                   findings=(*decision.blocking, *decision.unapproved))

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
        return tuple(f for f in check(args, indices, poll=False).findings
                     if not (f.details.get("convention") and
                             any((key,) in bad for key in f.needs or ())))

    def preview(args):
        if ctx.workspace is None:
            return _out(no_study(run_script.step.name))
        try:
            values, findings = preview_script(ctx, request(args))
        except Refused as exc:
            values, findings = {}, exc.findings
        decision = decide(findings, person=bool(ctx.person))
        values.update(allowed=decision.allowed, accepted=decision.approved)
        shown = [*decision.blocking, *decision.unapproved, *decision.advisory]
        return Out(values=values, units={"core_h_estimate": "core-h", "walltime_min": "min"},
                   findings=tuple(shown))

    def run(args):
        return _out(run_script(ctx, request(args)))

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
    }, state={}, ctx=ctx, read_state=lambda _: _state(ctx), read_cost=accounting.read_cost,
        details=lambda: script_conventions(ctx), steps=(run_script.step,))
