"""Inspect a workflow's spec and carry it through preparation to a proposal."""

from copy import deepcopy

import yaml
from pydantic import BaseModel, Field, ValidationError

from myrmidon.console.contract import Action, Out, Thing, form
from myrmidon.console.status import status
from myrmidon.core.access import SessionPolicy, authorize, require_unsealed, visible
from myrmidon.core.mandate import read_mandate
from myrmidon.core.study_spec import (
    SPEC_FILE,
    parse_spec,
    read_spec,
    spec_model,
    undecided,
    workflow,
    workflow_entries,
)
from myrmidon.core.tool import Refused, ToolContext, no_study
from myrmidon.core.validation import Precondition, decide, invalid_fields
from myrmidon.core.workspace import MANDATE_FILE, PROTOCOL_FILE
from myrmidon.errors import MyrmidonError
from myrmidon.execution.jobs import build_system
from myrmidon.orchestration.mandate import write_mandate
from myrmidon.orchestration.protocol import write_study_protocol
from myrmidon.orchestration.spec import (
    build_problems,
    build_spec,
    pinned_path,
    preview_spec,
    spec_rows,
    starting_specs,
)
from myrmidon.text import YAML_LOADER


class Form(BaseModel, extra="forbid"):
    kind: str | None = Field(None, description="Registered design kind. Omit to list kinds.")
    section: str | None = Field(None, description="One schema definition by name, or root.")
    spec: dict | None = Field(None, description="Draft to identify the kind and undecided fields.")


class Draft(BaseModel, extra="forbid"):
    spec: dict | str = Field(SPEC_FILE, description="Study spec as an object or a file name.")


def _problem(problem, step="check"):
    field, _, _ = problem.partition(": ")
    return Precondition(id="SPEC_PROBLEM", message=problem, needs=[field],
                        means=f"The design cannot complete {step}.",
                        details={"field": field, "step": step}, suggestion="design describe")


def _parse(data, findings=None):
    try:
        return parse_spec(data)
    except ValidationError as exc:
        issues = exc.errors()
        # A model-wide validator can name the field in its own problem.
        for issue in issues:
            if not issue["loc"]:
                problem = str(issue.get("ctx", {}).get("error", ""))
                field, sep, _ = problem.partition(": ")
                issue["loc"] = tuple(field.split(".")) if sep else ("spec",)
        errors = list(invalid_fields(spec_model(data), issues, action="design check",
                                     describe="design describe"))
        if findings is not None and isinstance(data, dict):
            # Keep the original refusal. Check independent declarations only if the
            # registered schema can read them without the rejected fields.
            remaining = deepcopy(data)
            for issue in issues:
                *path, key = issue["loc"]
                section = remaining
                for part in path:
                    if not isinstance(section, dict):
                        break
                    section = section.get(part)
                if isinstance(section, dict):
                    section.pop(key, None)
            try:
                draft = parse_spec(remaining)
            except (ValidationError, MyrmidonError):
                pass
            else:
                findings.extend(errors)
                return draft
        raise Refused(errors) from exc
    except MyrmidonError as exc:
        raise Refused([_problem(str(exc))]) from exc


def _describe(args):
    draft = _parse(args.spec) if args.spec is not None else None
    kind = draft.design.kind if draft else args.kind
    if kind is None:
        return Out(values={"workflows": sorted(workflow_entries()),
                           "templates": sorted(starting_specs())})
    owner = workflow(kind)
    if not owner or not owner.spec:
        raise Refused([_problem(f"design.kind: no workflow answers {kind}")])
    schema = form(owner.spec)
    definitions = schema.get("$defs", {})
    values = {"kind": kind, "sections": ["root", *definitions]}
    if args.section == "root":
        schema.pop("$defs", None)
    elif args.section is not None:
        if args.section not in definitions:
            raise Refused([_problem(f"section: no definition named {args.section}")])
        schema = definitions[args.section]
    if draft:
        values["undecided"] = undecided(draft)
    else:
        values["templates"] = {name: undecided(start) for name, path in starting_specs().items()
                               if (start := read_spec(path)).design.kind == kind}
    return Out(values={**values, "schema": schema})


def _read(ctx, given):
    policy = SessionPolicy.of(ctx)

    def path(name):
        return authorize(policy, ctx.workspace.resolve(name), "read", named=name)

    if isinstance(given, str):
        source = path(given)
        require_unsealed(policy, source)
        try:
            text = source.read_text()
            data = yaml.load(text, Loader=YAML_LOADER)
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise Refused([_problem(f"spec: {exc}")]) from exc
    else:
        data = given
        text = yaml.safe_dump(data, sort_keys=False)
    findings = []
    spec = _parse(data, findings)
    for name in spec.input_files():
        require_unsealed(policy, path(name))
    for name in spec.reserved_files():
        path(name)
    return spec, text, findings


def _build(ctx, spec, text):
    with ctx.workspace.proposal() as changes:
        built = build_spec(ctx, spec, text)
        if built.ok:
            changes.pop_all()
    last = built.last
    values = {"step": built.step, "reused": built.reused}
    files = ()
    if last and (built.ok or not last.ok or last.job_id):
        values["provenance_id"] = last.provenance_id
        if last.job_id:
            values["job_id"] = last.job_id
        if last.failure == "raised":
            return Out.raised("design", last.error.code, **values)
        if not last.ok:
            findings = list(last.findings)
            error = last.error
            decision = decide(findings)
            if decision.allowed:
                findings.insert(0, Precondition(
                    id=error.code, message=error.message,
                    means=f"The build stopped at {built.step}.",
                    suggestion=error.hint or "design check"))
            values.update(ok=False, failure=last.failure, error=error.model_dump(mode="json"))
            return Out(values=values, messages=(last.summary,), findings=tuple(findings))
    if built.ok:
        proposal = built.mandate
        values.update(status=proposal.status, approved=proposal.approved,
                      estimate_core_h=proposal.estimate_core_h, unpriced=proposal.unpriced,
                      ceiling_core_h=proposal.ceiling_core_h, questions=proposal.questions)
        path = pinned_path(ctx.workspace, read_mandate(ctx.workspace))
        files = (path, PROTOCOL_FILE, MANDATE_FILE)
    return Out(values=values, files=files,
               units={"estimate_core_h": "core-h", "ceiling_core_h": "core-h"},
               findings=tuple(_problem(p, built.step) for p in built.problems))


def design(ctx: ToolContext, **counters) -> Thing:
    """Read the study's current position and the balances that apply to this session."""
    study = status(ctx, **counters)
    current = None

    def position(out):
        held = study.read_state(out)
        ws = ctx.workspace
        if ws and not any(f.id == "STUDY_VIEW_FAILED" for f in out.findings):
            mandate = read_mandate(ws)
            path = pinned_path(ws, mandate)
            held.update(protocol=(ws.root / PROTOCOL_FILE).is_file(),
                        mandate=mandate.status if mandate else None,
                        spec=path if path and visible(SessionPolicy.of(ctx), ws.resolve(path))
                        else None)
        return held

    def state(out):
        nonlocal current
        checked, current = current, None
        return checked if checked is not None else position(out)

    def inspect(args, *, preview=False, build=False):
        nonlocal current
        if ctx.workspace is None:
            return Out(findings=tuple(no_study("design").findings))
        # Verify the records before consulting pins or preparing a revision.
        view = Out()
        current = position(view)
        if view.findings:
            return view
        spec, text, findings = _read(ctx, args.spec)
        problems = build_problems(ctx, spec)
        if current["protocol"] and current["spec"] is None:
            problems.append("protocol: the study already has a protocol without a pinned spec")
        try:
            stages, issues = preview_spec(ctx, spec, price=preview and not (findings or problems))
            problems.extend(issues)
        except ValidationError as exc:
            problems.extend(f"{'.'.join(map(str, e['loc'])) or 'stages'}: {e['msg']}"
                            for e in exc.errors())
        if findings:
            return Out(findings=(*findings, *map(_problem, problems)))
        rows = spec_rows(ctx, spec)
        values = {"kind": spec.design.kind,
                  "undecided": [r["field"] for r in rows if r["origin"] == "undecided"],
                  "defaults": {r["field"]: r["value"] for r in rows if r["origin"] == "default"},
                  "origins": {r["field"]: r["basis"] for r in rows if r["origin"] == "default"}}
        if problems:
            return Out(values=values, findings=tuple(map(_problem, problems)))
        if build:
            current = None
            result = _build(ctx, spec, text)
            result.values.update(values)
            return result
        if preview:
            priced = sum(r["core_h"] for r in stages if r["core_h"] is not None)
            values.update(estimate_core_h=priced,
                          unpriced=[r["stage"] for r in stages if r["core_h"] is None],
                          stages=stages)
            return Out(values=values, units={"estimate_core_h": "core-h", "core_h": "core-h",
                                             "walltime_min": "min", "duration_ps": "ps"})
        return Out(values=values)

    refused = {"spec": {}}
    return Thing("design", {
        "describe": Action("List workflows or show a spec schema. Null descriptions are unwritten.",
                           _describe, Form, valid={}, refused={"kind": ""}),
        "check": Action("List problems and unresolved choices without preparing the study.",
                        inspect, Draft, valid={}, refused=refused),
        "preview": Action("Estimate stage bookings before system preparation. Reserve nothing.",
                          lambda args: inspect(args, preview=True), Draft,
                          valid={}, refused=refused),
        "do": Action("Build the checked spec through recorded steps up to the proposal.",
                     lambda args: inspect(args, build=True), Draft, valid={}, refused=refused),
        "show": "A draft is supplied per call. Check it to see defaults and undecided fields.",
        "diff": "A call takes one draft. Preview each revision separately.",
        "explain": "Describe gives the written field meanings. Check identifies problems.",
        "try": "Preparation can write files or book a job. Preview estimates the stages.",
    }, state={}, ctx=ctx, read_state=state, read_cost=study.read_cost,
        steps=(*study.steps, build_system.step, write_study_protocol.step, write_mandate.step),
        delegates_booking=True)
