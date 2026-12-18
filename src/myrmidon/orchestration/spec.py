"""A study spec carried into a study: checked against what the harness knows, its system built
through the recorded steps, compiled to the protocol and the mandate, and shown as the table
of its fields with who decided each.

The spec writes the mandate: its question is the spec's aim, its locks compile from the
spec's (each to the stage field or engine key that can hold it), and the spec revision is
archived in the study and pinned by its bytes among the mandate's files, so the approval
covers the design and the measurements the protocol does not hold."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml
from pydantic import ValidationError

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.mandate import SPEC_PINS, over_ceiling
from myrmidon.core.observation import Observation
from myrmidon.core.simulation import CriteriaSet, Criterion
from myrmidon.core.study_spec import (
    CompiledSpec,
    StudySpec,
    WorkflowBuild,
    undecided,
    value_at,
    workflow,
    workflow_data,
    workflow_root,
)
from myrmidon.core.tool import ToolContext, require_step

STATED = "stated in the spec"
#: where a workflow package keeps its own criteria sets, and the framework its shared ones,
#: each as ``<name>@<version>.yaml``
CRITERIA = "criteria"


def starting_specs() -> dict[str, Path]:
    """Starting specs by name, with the workflow packages taking precedence."""
    from myrmidon import knowledge

    shared = Path(knowledge.__file__).parent / "specs"
    paths = workflow_data("specs", "*.yaml") + sorted(shared.glob("*.yaml"))
    return {path.stem: path for path in reversed(paths)}


def spec_problems(spec: StudySpec, ctx: ToolContext | None = None) -> list[str]:
    """What keeps the spec from compiling, each as ``field: cause``: a framework value nobody
    decided, what the workflow of the design's kind finds (``problems``), and what keeps the
    criteria set from being resolved."""
    held = workflow(spec.design.kind)
    judged = resolved_criteria(spec, ctx.config.criteria_set if ctx is not None else None)[2]
    if held is None or held.spec is None:
        return [f"{name}: undecided" for name in undecided(spec)] + judged + [
            f"design.kind: no workflow answers {spec.design.kind}"]
    own = set(held.undecided(spec)) if held.undecided else set()
    return [f"{name}: undecided" for name in undecided(spec) if name not in own] + \
        (held.problems(spec, ctx) if held.problems else []) + judged


def criteria_source(spec: StudySpec, preferred: str | None = None) -> tuple[str, str]:
    """(the criteria set a spec is judged against as ``<name>@<version>``, where it comes
    from): the one the spec names; else the lab's preferred set (``preferred``, the machine
    config's ``criteria_set``); else the one the design's template names: the starting spec
    named by the kind, in the workflow package that answers it or the framework's, else the
    package's own (named as the package); ("", "") where none does."""
    from myrmidon import knowledge
    from myrmidon.text import YAML_LOADER

    if spec.criteria is not None and spec.criteria.set_:
        return spec.criteria.set_, STATED
    if preferred:
        return preferred, "the lab's preferred set (machine config criteria_set)"
    package = workflow_root(spec.design.kind)
    templates = [Path(knowledge.__file__).parent / "specs" / f"{spec.design.kind}.yaml"]
    if package is not None:
        templates[:0] = [package / "specs" / f"{spec.design.kind}.yaml"]
        templates.append(package / "specs" / f"{package.name}.yaml")
    template = next((path for path in templates if path.is_file()), None)
    named = ((yaml.load(template.read_text(), Loader=YAML_LOADER) or {}).get("criteria") or {}
             if template is not None else {})
    return ((named["set"], f"the {template.stem} template's set") if named.get("set")
            else ("", ""))


def resolved_criteria(spec: StudySpec, preferred: str | None = None
                      ) -> tuple[CriteriaSet | None, str, list[str]]:
    """(the criteria set a spec is judged against, resolved: the set's criteria with the
    values the spec states for the study in place, and its digest; where it comes from
    (``criteria_source``); what keeps it from being resolved, each as ``field: cause``).
    The set is read from the workflow package of the design's kind first, then from the
    framework's (``knowledge/criteria/``); a criterion no value decides is undecided. A
    value of named fields the spec states in part keeps the set's value of each field it
    does not state."""
    ref, origin = criteria_source(spec, preferred)
    stated = spec.criteria.overrides if spec.criteria is not None else {}
    if not ref:
        return None, "", [f"criteria.overrides.{name}: no criteria set is named to hold it"
                          for name in stated]
    shipped, missing = shipped_criteria(spec, ref)
    if shipped is None:
        return None, origin, [missing]
    problems = [f"criteria.overrides.{name}: no criterion of {ref}" for name in stated
                if name not in shipped.criteria]
    out = shipped.model_copy(update={"criteria": {
        name: Criterion.model_validate({**c.model_dump(), "origin": "researcher", "value": (
            {**c.value, **stated[name]}
            if isinstance(c.value, dict) and isinstance(stated[name], dict) else stated[name])})
        if name in stated else c for name, c in shipped.criteria.items()}})
    out.digest = out.computed_digest()
    problems += [f"criteria.{name}: undecided" for name, c in out.criteria.items()
                 if c.value is None]
    return out, origin, problems


def shipped_criteria(spec: StudySpec, ref: str) -> tuple[CriteriaSet | None, str]:
    """(the criteria set ``ref`` (``<name>@<version>``) as it ships, read from the workflow
    package of the design's kind first, then from the framework's; what keeps it from being
    read, as ``criteria.set: cause``)."""
    from myrmidon import knowledge
    from myrmidon.text import YAML_LOADER

    package = workflow_root(spec.design.kind)
    roots = [package] if package is not None else []
    roots.append(Path(knowledge.__file__).parent)
    found = next((path for root in roots
                  if (path := root / CRITERIA / f"{ref}.yaml").is_file()), None)
    if found is None:
        return None, f"criteria.set: no criteria set {ref}"
    shipped = CriteriaSet.model_validate(yaml.load(found.read_text(), Loader=YAML_LOADER))
    if f"{shipped.name}@{shipped.version}" != ref:
        return None, f"criteria.set: {found.name} holds {shipped.name}@{shipped.version}"
    return shipped, ""


def bare_key(key: str) -> str:
    """An engine key as any engine spells it: ``&CPMD/MAXSTEP``, ``MAXSTEP`` and ``maxstep``
    alike."""
    return key.strip("&").rstrip("/").split("/")[-1].lower().replace("-", "_")


def length_keys() -> set[str]:
    """The keys of any engine's run input that state how long a run goes."""
    from myrmidon.engines.registry import adapters

    return {bare_key(key) for engine in adapters() for key in engine.length_keys}


def compile_spec(ctx: ToolContext, spec: StudySpec, systems: dict[str, dict[str, str]],
                 archived: str, artifacts: dict[str, ArtifactRef] | None = None
                 ) -> CompiledSpec:
    """The protocol and mandate calls a spec states over its built systems (``systems``: per
    arm of a chemical-state comparison, else one under "", each its structure, topology and
    index), compiled by the workflow of the design's kind; with the criteria set the claims
    are judged against, resolved with its digest (``resolved_criteria``), in the protocol."""
    held = workflow(spec.design.kind)
    if held is None or held.compile_spec is None:
        return CompiledSpec(problems=[f"design.kind: no workflow answers {spec.design.kind}"])
    out = held.compile_spec(ctx, spec, systems, archived,
                            **({} if artifacts is None else {"artifacts": artifacts}))
    criteria, _, problems = resolved_criteria(spec, ctx.config.criteria_set)
    out.problems += [p for p in problems if p not in out.problems]
    if criteria is not None and not out.problems:
        out.protocol["criteria"] = criteria.model_dump(mode="json")
    return out


def arm_files(systems: dict[str, dict[str, str]]) -> list[str]:
    """The files of every system the design builds beyond the first, each once: an arm's
    stages are built from its own structure, topology and index, so the approval pins them
    as it pins the first system's, which the protocol holds."""
    first, *others = systems.values()
    return list(dict.fromkeys(path for files in others for path in files.values()
                              if path not in first.values()))


def archive_spec(ws, text: str) -> str:
    """The spec revision's bytes kept in the study, under the digest of those bytes: its
    workspace path. A revision archived before keeps its file."""
    digest = hashlib.sha256(text.encode()).hexdigest()
    path = ws.root / SPEC_PINS / f"{digest[:12]}.yaml"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        ws.proposal_file(path).write_text(text)
    return ws.relpath(path)


def _reused(ws, tool: str, params: dict, *, auto_walltime: bool = False) -> list | None:
    """The outputs of the latest recorded call of ``tool`` with exactly these params (an
    unset value and an empty one alike), whose files, those it read and those it wrote,
    still hold the bytes it recorded; None when there is none to reuse. A call that wrote
    nothing is never reused. For a job use the collection, never its launch files."""
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon.orchestration.position import LedgerView

    def stated(values: dict) -> dict:
        # A collected job can change the pace that sizes its next call.
        return {k: v for k, v in values.items() if v not in (None, [], {})
                and not (auto_walltime and k == "walltime_min")}

    def held(ref) -> bool:
        path = ws.resolve(ref.path)
        return path.is_file() and sha256_cached(path) == ref.sha256

    view = LedgerView.read(ws)
    store = existing_jobstore(ws)
    submitted = {r.meta.get("event_id") for r in store.list()} if store else set()
    for event in reversed(view.calls):
        if event.tool != tool or not event.ok or stated(event.params) != stated(params):
            continue
        result = view.collections.get(event.event_id) if event.event_id in submitted else event
        if result and result.ok and result.outputs and all(
                held(ref) for ref in [*event.inputs, *result.inputs, *result.outputs]):
            return result.outputs
    return None


@dataclass
class SpecBuild:
    """How far a spec was carried: ``ready`` (the mandate awaits approval), else the step
    it stopped at and why, each problem by its field."""

    ok: bool
    step: str
    problems: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    mandate: Observation | None = None
    last: Observation | None = None


def system_request(model, structure, ligands, prefix):
    """The build request shared by workflows that solvate a selected structure."""
    from myrmidon.execution.jobs import BuildRequest

    return BuildRequest(structure=structure, ligands=ligands,
                        forcefield=model.force_field, water=model.water, box_type=model.box.shape,
                        distance_nm=model.box.clearance_nm, neutralize=model.ions.neutralise,
                        concentration_mol_l=model.ions.salt_molar, output_prefix=prefix)


def system_problems(spec: StudySpec) -> list[str]:
    """Validate the model before selection supplies the structure and components."""
    model, source = spec.system.model, spec.system.source
    if not model or not model.box or not model.water:
        return []  # the undecided fields are reported separately
    try:
        system_request(model, source.structure or source.pdb, [], "system")
    except ValidationError as exc:
        return [f"system.model.water: {error['msg']}" for error in exc.errors()]
    return []


def _reserved_problems(ws, spec):
    from myrmidon.core.access import is_record

    return [f"{field}: study records cannot be reserved as inputs"
            for field, name in spec.reserved_inputs().items()
            if is_record(ws.root, ws.resolve(name))]


def build_problems(ctx: ToolContext, spec: StudySpec) -> list[str]:
    """Check under the same restrictions the build will apply, without changing the study."""
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.engines.facts import data_dir_of, system_facts
    from myrmidon.knowledge.methods import MethodStore, methods_for

    if getattr(spec.design, "blinded", False):
        ctx = replace(ctx, session_blinded=True)
    problems = [*spec_problems(spec, ctx), *_reserved_problems(ctx.workspace, spec)]
    if spec.system.source.pdb and ctx.blinded:
        problems.append("system.source.structure: supply a local receptor file for a blinded study")
    if model := spec.system.model:
        files = {kind: ctx.workspace.resolve(path)
                 for kind, path in spec.system.source.files.items()}
        facts = system_facts({k: p for k, p in files.items() if p.is_file()},
                             data_dir_of(ctx.engines), {"forcefield"}).value
        ff = facts.get("forcefield")
        protocol = SimulationSpec(hamiltonian={"mm": model.force_field})
        methods = methods_for(protocol, MethodStore.default(), ff.value if ff else None)
        problems.extend(f"system.model.force_field: {why}" for why in methods.missing)
    return problems


def preview_spec(ctx: ToolContext, spec: StudySpec, *, price: bool = True
                 ) -> tuple[list[dict], list[str]]:
    """Stage bookings and compiler problems before preparation. Validate alone without pricing."""
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.execution.accounting import cores_booked
    from myrmidon.execution.pace import price_stages, read_paces
    from myrmidon.orchestration.mandate import MandateStatement, lock_problems, unread_targets
    from myrmidon.orchestration.protocol import ProtocolStatement

    owner = workflow(spec.design.kind)
    plan = (owner.preview_spec(spec) if owner.preview_spec else
            compile_spec(ctx, spec, {"": spec.system.source.files}, ""))
    if plan.problems or not plan.protocol:
        return [], plan.problems
    ProtocolStatement.model_validate(plan.protocol)
    protocol = SimulationSpec(**{key: plan.protocol[key]
                                for key in ("stages", "hamiltonian", "protocol")
                                if key in plan.protocol})
    locks = MandateStatement.model_validate(plan.mandate).locks or []
    problems = [f"locks: {why}" for why in lock_problems(protocol, locks)]
    problems += [f"locks: {f.message}" for f in unread_targets(ctx, locks, protocol.stages)]
    if problems or not price:
        return [], problems
    compute = ctx.config.compute
    prices = price_stages(protocol, compute, read_paces(ctx.config.pace_file), locks)
    rows = []
    for stage in protocol.stages:
        price = prices[stage.name]
        row = price.model_dump(mode="json", exclude={"resources"})
        row.update(stage.model_dump(mode="json", exclude_none=True, include={
            "kind", "regime", "steps", "duration_ps", "starts_from", "parallel_group"}))
        row["gpus"] = stage.gpus
        if price.resources:
            row.update(cores=cores_booked(price.resources, compute),
                       partition=price.resources.partition)
        elif price.core_h is not None:
            partition, billing = compute.billing()
            row.update(cores=billing.cores_per_node, partition=partition)
        rows.append(row)
    if owner.prices:
        rows.extend(owner.prices(ctx, spec))
    return rows, []


def build_spec(ctx: ToolContext, spec: StudySpec, text: str) -> SpecBuild:
    """The study a spec states, carried to its mandate through the recorded steps: the
    deposit fetched and the systems built by the workflow of the design's kind (each step
    reused where a recorded call with the same values left its files as they were), the spec
    revision archived, the protocol and the mandate written.
    A step booked as a job pauses the build until its outputs have been collected."""
    from myrmidon.engines.structure.prepare import FetchPdbRequest, fetch_pdb
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol

    if reserved := _reserved_problems(ctx.workspace, spec):
        return SpecBuild(ok=False, step="check", problems=reserved)
    ctx.workspace.restrict_access(spec.reserved_files(),
                                  blinded=getattr(spec.design, "blinded", False))
    problems = build_problems(ctx, spec)
    if problems:
        return SpecBuild(ok=False, step="check", problems=problems)
    ws = ctx.workspace
    result = SpecBuild(ok=False, step="build")

    def step(run, request, field: str, *, reuse=True) -> list | None:
        """The files one recorded step wrote: a recorded call of it with the same values,
        its files unchanged, else the step run now; None where it failed or left a job to
        collect first (a ligand's charges too large to compute in the session)."""
        name = run.step.name
        require_step(name)
        if reuse:
            # matched as its event records it: sized as run_step sizes a call (as given where
            # sizing fails), None left out
            try:
                recorded = request.sized(ctx) if hasattr(request, "sized") else request
            except Exception:  # noqa: BLE001 — run_step runs such a call as given
                recorded = request
            held = _reused(ws, name, recorded.model_dump(mode="json", exclude_none=True),
                           auto_walltime=getattr(request, "walltime_min", 0) is None)
            if held is not None:
                result.reused.append(name)
                return held
        obs = result.last = run(ctx, request)
        if not obs.ok or obs.job_id:
            result.step = name
            result.problems.append(f"{field}: {obs.summary}" if not obs.ok else
                                   f"{field}: collect job {obs.job_id} with job_status "
                                   "before resuming the build")
            return None
        return obs.artifacts

    source = spec.system.source
    systems: dict[str, dict[str, str]] = {}
    artifacts: dict[str, ArtifactRef] | None = None
    if source.files:
        systems[""] = dict(source.files)
    deposit = source.structure
    if source.pdb:
        fetched = step(fetch_pdb, FetchPdbRequest(pdb_id=source.pdb), "system.source")
        if fetched is None:
            return result
        deposit = fetched[0].path
    held = workflow(spec.design.kind)
    if held and held.build:  # a workflow builds the systems it runs on
        built = held.build(ctx, spec, deposit, step)
        if isinstance(built, str):
            result.problems.append(built)
        if built is None or isinstance(built, str):
            return result
        if isinstance(built, WorkflowBuild):  # its systems complete, its files to pin beside
            systems, artifacts = dict(built.systems), built.artifacts
        else:
            systems.update(built)
    archived = archive_spec(ws, text)
    compiled = compile_spec(ctx, spec, systems, archived, artifacts)
    if compiled.problems:
        result.step, result.problems = "compile", compiled.problems
        return result
    written = write_study_protocol(ctx, ProtocolStatement.model_validate(compiled.protocol))
    result.last = written
    if not written.ok:
        result.step, result.problems = "protocol", [f"protocol: {written.summary}"]
        return result
    mandate = write_mandate(ctx, MandateStatement.model_validate(
        {**compiled.mandate, **({"revise": True, "reason": "the spec was revised"}
                                if _approved_before(ctx) else {})}))
    result.mandate = result.last = mandate
    if not mandate.ok:
        result.step, result.problems = "mandate", [f"mandate: {mandate.summary}"]
        return result
    over = over_ceiling(mandate.estimate_core_h or 0.0, mandate.ceiling_core_h or 0.0)
    if over:  # no critic reads a proposal the researcher's ceiling cannot fund
        result.step, result.problems = "budget", [f"budget.ceiling_core_h: {over}"]
        return result
    result.ok, result.step = True, "ready"
    return result


def _approved_before(ctx: ToolContext) -> bool:
    from myrmidon.core import mandate as mandates

    return bool(mandates.approved_digests(ctx.workspace))


def spec_rows(ctx: ToolContext | None, spec: StudySpec, *, every_criterion: bool = False
              ) -> list[dict]:
    """The spec's fields as the approval reads them, each with its value, who decided it,
    the basis, and whether it is locked: a value the spec states is the researcher's once
    they approve the view that shows it; one the published sequence or method gives is a
    default; a field nobody filled is undecided. A choice the agent recorded on a field
    (a decision whose subject is the field's path) is the agent's, with its basis. The
    criteria set is one row (its name, version, where it comes from and its digest), then
    a row for each criterion the study values itself and each left undecided; every
    criterion of the set where ``every_criterion``. A field the spec's workflow reads for the
    approval (``StudySpec.readings``), such as a contrast, says what its value means, and one
    the spec leaves to be inferred shows the value in effect as a default. The reason the
    spec gives for a field
    stands beside its row, or the first row within it; a reason for a field that has no row
    is a row of its own. ``reasoned``: whether the spec gives a reason for the row's field
    or one it lies within, or the agent's decision states its basis."""
    from myrmidon.core.evidence import study_decisions

    decided = {}
    if ctx is not None and ctx.workspace is not None:
        decided = {d.subject: d for _, d in study_decisions(ctx.workspace.ledger.events())}
    locked = {lock.field: lock.said for lock in spec.locks}
    rows = []

    def row(path: str, value, origin: str, basis: str = ""):
        decision = decided.get(path)
        if decision is not None and decision.by == "model":
            origin, basis = "agent", decision.basis.says
        lock = next((said for f, said in locked.items()
                     if path == f or path.startswith(f + ".")), None)
        rows.append({"field": path, "value": value, "origin": origin,
                     "basis": f"\"{lock}\"" if lock else basis, "lock": lock is not None,
                     "reason": ""})

    owner = workflow(spec.design.kind)
    lengths = owner.length_fields if owner is not None else ()

    def walk(path: str, value):
        if value in ({}, []):
            return
        if isinstance(value, dict) and (path.count(".") < 2 or path in lengths):
            for key, inner in value.items():
                walk(f"{path}.{key}", inner)
        else:
            length = path in lengths or path.rpartition(".")[0] in lengths
            row(path, value, "researcher", STATED if length else "")

    data = spec.model_dump(mode="json", by_alias=True, exclude_none=True,
                           exclude={"aim", "locks", "schema_", "criteria", "reasons"})
    for key, value in data.items():
        walk(key, value)
    if owner is not None and owner.default_rows is not None:
        for path, value, basis in owner.default_rows(spec):
            row(path, value, "default", basis)
    for name in undecided(spec):
        row(name, None, "undecided")
    judged, origin, _ = resolved_criteria(spec, ctx.config.criteria_set if ctx else None)
    if judged is not None:
        row("criteria.set", f"{judged.name}@{judged.version}",
            "researcher" if origin == STATED else "default",
            f"{judged.title}; {origin}; digest {judged.digest[:12]}")
    stated = spec.criteria.overrides if spec.criteria is not None and judged is not None else {}
    shipped = (shipped_criteria(spec, f"{judged.name}@{judged.version}")[0]
               if any(isinstance(v, dict) for v in stated.values()) else None)
    for name, c in judged.criteria.items() if judged is not None else ():
        if every_criterion or c.origin == "researcher" or c.value is None:
            # a field the override names that the set's value of the criterion does not hold
            # is a fact the approval shows: it is kept, and nothing reads it
            set_value = (shipped.criteria[name].value
                         if shipped is not None and name in shipped.criteria else None)
            stray = ([key for key in stated[name] if key not in set_value]
                     if isinstance(set_value, dict) and isinstance(stated.get(name), dict) else [])
            row(f"criteria.{name}", c.value, "undecided" if c.value is None else
                "researcher" if c.origin == "researcher" else "default",
                "; ".join([f"{' '.join(c.means.split())} (governs {c.governs.words()})",
                           *(f"field not in the criterion: {key}" for key in stray)]))
    for path, (value, means, inferred) in spec.readings().items():
        held = next((r for r in rows if path == r["field"] or path.startswith(r["field"] + ".")),
                    None)
        if held is None:
            row(path, value, "default" if inferred else "researcher")
            held = rows[-1]
        elif inferred:
            held.update(value=value, origin="default")
        held["basis"] = "; ".join(filter(None, [held["basis"], means]))
    for path, reason in spec.reasons.items():
        held = (next((r for r in rows if r["field"] == path), None)
                or next((r for r in rows if r["field"].startswith(path + ".")), None))
        if held is None:
            row(path, value_at(spec, path),
                "researcher" if _holds_field(spec, path) else "no such field in the spec")
            held = rows[-1]
        held["reason"] = "; ".join(filter(None, [held["reason"], reason]))
    for held in rows:  # a reason given for a field covers every row within it
        path = held["field"]
        held["reasoned"] = held["origin"] == "agent" or any(
            path == given or path.startswith(given + ".") for given in spec.reasons)
    return rows


def _holds_field(spec: StudySpec, path: str) -> bool:
    """Whether a dotted path names a field of the spec's models, stated or not (a key of a
    mapping, or an index of a list, only where the spec states it)."""
    from typing import get_args

    from pydantic import BaseModel

    def model_of(annotation) -> type[BaseModel] | None:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return annotation
        return next(filter(None, map(model_of, get_args(annotation))), None)

    node, kind = spec, type(spec)
    for part in path.split("."):
        if isinstance(node, dict):
            if part not in node:
                return False
            node, kind = node[part], type(node[part])
            continue
        if isinstance(node, list):
            if not (part.isdigit() and int(part) < len(node)):
                return False
            node, kind = node[int(part)], type(node[int(part)])
            continue
        cls = type(node) if isinstance(node, BaseModel) else model_of(kind)
        name = next((n for n, f in (cls.model_fields if cls else {}).items()
                     if part in (n, f.alias)), None)
        if name is None:
            return False
        node, kind = getattr(node, name, None), cls.model_fields[name].annotation
    return True


def length_origins(spec: StudySpec, names: list[str]) -> dict[str, str]:
    """Where the workflow took each compiled stage's length from, where known."""
    held = workflow(spec.design.kind)
    return held.length_origins(spec, names) if held and held.length_origins else {}


def render_rows(rows: list[dict], detail: bool = False) -> str:
    """The table of the spec's rows: field, value, origin, basis with the reason given,
    lock. With ``detail``, a stated or default choice of the system or the method that
    carries no reason is said to record none."""
    import json

    def cell(value) -> str:
        if value is None:
            return "—"
        return value if isinstance(value, str) else json.dumps(value, separators=(", ", ": "))

    lines = [("field", "value", "origin", "basis")] + [
        (r["field"], cell(r["value"]), r["origin"],
         "; ".join(filter(None, [r["basis"], r["reason"] and f"reason: {r['reason']}",
                                 "reason: none recorded" if detail and not r["reasoned"]
                                 and r["origin"] in ("researcher", "default")
                                 and r["field"].startswith(("system.", "method.")) else ""]))
         + ("  LOCK" if r["lock"] else "")) for r in rows]
    widths = [min(max(len(line[i]) for line in lines), 48) for i in range(3)]
    return "\n".join(f"{a:<{widths[0]}}  {b[:48]:<{widths[1]}}  {c:<{widths[2]}}  {d}".rstrip()
                     for a, b, c, d in lines)


def pinned_path(ws, mandate) -> str | None:
    """The archived spec named by the mandate, if its file still exists."""
    for pin in mandate.system_pins if mandate else ():
        if pin.path.startswith(SPEC_PINS) and ws.resolve(pin.path).is_file():
            return pin.path
    return None


def pinned_spec(ws) -> tuple[str, StudySpec] | None:
    """The spec revision the study's mandate pins, (its path, the spec); None for a study
    started without one."""
    from myrmidon.core import mandate as mandates
    from myrmidon.core.study_spec import read_spec

    path = pinned_path(ws, mandates.read_mandate(ws))
    return (path, read_spec(ws.resolve(path))) if path else None


def spec_view(ctx: ToolContext, detail: bool = False) -> str:
    """The table of the spec revision the mandate pins, as the approval shows it above the
    mandate (``detail``: as ``render_rows`` states it for the model and an auditor); empty
    for a study started without one."""
    held = pinned_spec(ctx.workspace)
    if held is None:
        return ""
    path, spec = held
    return f"SPEC          {path}\n\n{render_rows(spec_rows(ctx, spec), detail)}\n\n"
