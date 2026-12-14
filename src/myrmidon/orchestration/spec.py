"""A study spec carried into a study: checked against what the harness knows, its system built
through the recorded steps, compiled to the protocol and the mandate, and shown as the table
of its fields with who decided each.

The spec writes the mandate: its question is the spec's aim, its locks compile from the
spec's (each to the stage field or engine key that can hold it), and the spec revision is
archived in the study and pinned by its bytes among the mandate's files, so the approval
covers the design and the measurements the protocol does not hold."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.mandate import SPEC_PINS, over_ceiling
from myrmidon.core.observation import Observation
from myrmidon.core.simulation import CriteriaSet, Criterion, Stage
from myrmidon.core.study_spec import StudySpec, undecided, value_at, workflow
from myrmidon.core.tool import ToolContext

#: the published sequence ``sampling`` sets where the spec names none (``sampling.protocol``):
#: classical conditioning, then the coupled anneal, NVE check, heating, equilibration and
#: production of a region crossing bonds
SAMPLED_PROTOCOL = "qmmm_covalent_region"
#: the spec's names for the stages of the published sequence it sets
ROLES = {"classical_equilibration": "equilibrate", "coupled_production": "production"}
#: the classical arm of a classical baseline: a production from the classical equilibration
CLASSICAL_PRODUCTION = "mm_production"
#: each stage length a spec states, by the stage word it sets
LENGTHS = {"sampling.classical.restrained_nvt_ps": "equilibrate_nvt",
           "sampling.classical.restrained_npt_ps": "equilibrate_npt",
           "sampling.classical.equilibration_ps": "classical_equilibration",
           "sampling.classical.production_ps": "classical_production",
           "sampling.coupled.production_ps": "coupled_production"}
#: where a spec states the length of a coupled stage before the production
COUPLED_STAGES = "sampling.coupled.stages"
STATED, DEFAULT = "stated in the spec", "protocol default"
#: where a workflow package keeps its own criteria sets, and the framework its shared ones,
#: each as ``<name>@<version>.yaml``
CRITERIA = "criteria"


def sampled_protocol(spec: StudySpec) -> str:
    """The published sequence the spec's sampling sets: the one it names
    (``sampling.protocol``), else ``SAMPLED_PROTOCOL``."""
    named = spec.sampling.protocol if spec.sampling is not None else None
    return named or SAMPLED_PROTOCOL


def published_stages(protocol: str) -> dict[str, Stage]:
    """The stages of a published sequence, by name; none for a name nothing is published
    under."""
    from myrmidon.knowledge.methods import ProtocolStore

    try:
        return {s.name: s for s in ProtocolStore.default().get(protocol).stages}
    except KeyError:
        return {}


def coupled_stages(protocol: str = SAMPLED_PROTOCOL) -> dict[str, Stage]:
    """The coupled stages of a published sequence whose length ``sampling.coupled.stages``
    states, by name: each before the production, whose length is ``production_ps``."""
    return {name: s for name, s in published_stages(protocol).items()
            if s.regime == "qmmm" and name != ROLES["coupled_production"]}


def spec_problems(spec: StudySpec, ctx: ToolContext | None = None) -> list[str]:
    """What keeps the spec from compiling, each as ``field: cause``: a framework value nobody
    decided, what the workflow of the design's kind finds (``problems``), and what keeps the
    criteria set from being resolved."""
    held = workflow(spec.design.kind)
    judged = resolved_criteria(spec, ctx.config.criteria_set if ctx is not None else None)[2]
    if held is None:
        return [f"{name}: undecided" for name in undecided(spec)] + judged + [
            f"design.kind: no workflow answers {spec.design.kind}"]
    own = set(held.undecided(spec))  # the workflow's own undecided fields stop it where it says
    return [f"{name}: undecided" for name in undecided(spec) if name not in own] + \
        held.problems(spec, ctx) + judged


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
    held = workflow(spec.design.kind)
    package = Path(held.__file__).parent if held is not None else None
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

    held = workflow(spec.design.kind)
    roots = [Path(held.__file__).parent] if held is not None else []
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


@dataclass
class CompiledSpec:
    """What a spec compiles to over its built system: the protocol call, the mandate call,
    and what kept it from compiling."""

    protocol: dict = field(default_factory=dict)
    mandate: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


@dataclass
class WorkflowBuild:
    """What a workflow's build hands its compiler: every system it runs on, by name (none
    where it runs no stage), and the files its compiler pins beyond them, each by a role
    the workflow names."""

    systems: dict[str, dict[str, str]]
    artifacts: dict[str, ArtifactRef] = field(default_factory=dict)


def compile_spec(ctx: ToolContext, spec: StudySpec, systems: dict[str, dict[str, str]],
                 archived: str, artifacts: dict[str, ArtifactRef] | None = None
                 ) -> CompiledSpec:
    """The protocol and mandate calls a spec states over its built systems (``systems``: per
    arm of a chemical-state comparison, else one under "", each its structure, topology and
    index), compiled by the workflow of the design's kind; with the criteria set the claims
    are judged against, resolved with its digest (``resolved_criteria``), in the protocol."""
    held = workflow(spec.design.kind)
    if held is None:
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
        path.write_text(text)
    return ws.relpath(path)


def _reused(ws, tool: str, params: dict) -> list | None:
    """The outputs of the latest recorded call of ``tool`` with exactly these params (an
    unset value and an empty one alike), whose files, those it read and those it wrote,
    still hold the bytes it recorded; None when there is none to reuse. A call that wrote
    nothing, a job submitted in its place, is never reused, nor one whose input a later
    step wrote anew (a system built from the selection before a revision)."""
    from myrmidon.core.artifacts import sha256_cached

    def stated(values: dict) -> dict:
        return {k: v for k, v in values.items() if v not in (None, [], {})}

    def held(ref) -> bool:
        path = ws.resolve(ref.path)
        return path.is_file() and sha256_cached(path) == ref.sha256

    for event in reversed(list(ws.ledger.events())):
        if event.tool != tool or not event.ok or not event.outputs \
                or stated(event.params) != stated(params):
            continue
        if all(held(ref) for ref in [*event.inputs, *event.outputs]):
            return event.outputs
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


def build_spec(ctx: ToolContext, spec: StudySpec, text: str) -> SpecBuild:
    """The study a spec states, carried to its mandate through the recorded steps: the
    deposit fetched and the systems built by the workflow of the design's kind (each step
    reused where a recorded call with the same values left its files as they were), the spec
    revision archived, the protocol and the mandate written.
    Nothing is booked; a ligand whose parameters are too large to compute in the session
    stops the build, its job named, for the researcher to state."""
    from myrmidon.engines.structure.prepare import FetchPdbRequest, fetch_pdb
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol

    problems = spec_problems(spec, ctx)
    if problems:
        return SpecBuild(ok=False, step="check", problems=problems)
    ws = ctx.workspace
    result = SpecBuild(ok=False, step="build")

    def step(run, request, field: str) -> list | None:
        """The files one recorded step wrote: a recorded call of it with the same values,
        its files unchanged, else the step run now; None where it failed or left a job to
        collect first (a ligand's charges too large to compute in the session)."""
        name = run.step.name
        # matched as its event records it: sized as run_step sizes a call (as given where
        # sizing fails), None left out
        try:
            recorded = request.sized(ctx) if hasattr(request, "sized") else request
        except Exception:  # noqa: BLE001 — run_step runs such a call as given
            recorded = request
        held = _reused(ws, name, recorded.model_dump(mode="json", exclude_none=True))
        if held is not None:
            result.reused.append(name)
            return held
        obs = run(ctx, request)
        if not obs.ok or obs.job_id:
            result.step = name
            result.problems.append(f"{field}: {obs.summary}" if not obs.ok else
                                   f"{field}: its calculation is too large for the session "
                                   f"and was submitted as job {obs.job_id}; state the files it "
                                   "writes as the ligand's own parameters (itp, gro)")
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
    if held is not None:  # a workflow builds the systems it runs on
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
    if not written.ok:
        result.step, result.problems = "protocol", [f"protocol: {written.summary}"]
        return result
    mandate = write_mandate(ctx, MandateStatement.model_validate(
        {**compiled.mandate, **({"revise": True, "reason": "the spec was revised"}
                                if _approved_before(ctx) else {})}))
    result.mandate = mandate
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

    def walk(path: str, value):
        if value in ({}, []):
            return
        if isinstance(value, dict) and (path.count(".") < 2 or path == COUPLED_STAGES):
            for key, inner in value.items():
                walk(f"{path}.{key}", inner)
        else:
            length = path in LENGTHS or path.startswith(COUPLED_STAGES + ".")
            row(path, value, "researcher", STATED if length else "")

    data = spec.model_dump(mode="json", by_alias=True, exclude_none=True,
                           exclude={"aim", "locks", "schema_", "criteria", "reasons"})
    for key, value in data.items():
        walk(key, value)
    template = sampled_protocol(spec)
    if spec.method is not None or spec.sampling is not None:  # it runs the coupled stages
        stated = spec.sampling.coupled.stages if spec.sampling and spec.sampling.coupled else {}
        for name, stage in coupled_stages(template).items():
            said = stated[name].model_fields_set if name in stated else set()
            kept = {"steps", "duration_ps", "annealing_factor"} - said
            if said & {"steps", "duration_ps"}:
                kept -= {"steps", "duration_ps"}
            held = stage.model_dump(mode="json", include=kept, exclude_none=True)
            # a stage stated in part keeps the rest of the protocol's on rows of their own
            rows_of = list(held.items()) if name in stated else [(None, held)] * bool(held)
            for key, value in rows_of:
                row(".".join(filter(None, [COUPLED_STAGES, name, key])), value, "default",
                    f"{DEFAULT} ({template})")
    published = published_stages(template)
    if spec.sampling is not None and spec.sampling.classical is not None:
        for path, word in LENGTHS.items():  # a restrained phase the spec leaves to the protocol
            if word in published and value_at(spec, path) is None:
                row(path, published[word].duration_ps, "default", f"{DEFAULT} ({template})")
    if spec.method is not None and spec.method.cutoff_ry is None:
        row("method.cutoff_ry", None, "default", f"{spec.method.preset} preset")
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
    """Whether each named stage of the compiled protocol has its length stated in the spec
    or keeps the protocol's: a stage is read as the published (or design-added) stage it
    copies, whatever arm prefix or start suffix the copy carries; a stage of no length is
    left out."""
    published = published_stages(sampled_protocol(spec))
    sampling = spec.sampling
    stated = {ROLES["coupled_production"], CLASSICAL_PRODUCTION}
    if sampling is not None and sampling.classical is not None:
        stated.add(ROLES["classical_equilibration"])
        stated |= {word for path, word in LENGTHS.items()
                   if word in published and value_at(spec, path) is not None}
    if sampling is not None and sampling.coupled is not None:
        stated |= {name for name, held in sampling.coupled.stages.items()
                   if held.steps or held.duration_ps}
    bases = sorted([*published, CLASSICAL_PRODUCTION], key=len, reverse=True)
    out = {}
    for name in names:
        base = next((b for b in bases
                     if re.fullmatch(rf"(?:\w+_)?{re.escape(b)}(?:_s\d+)?", name)), None)
        if base in stated:
            out[name] = STATED
        elif base in published and (published[base].steps or published[base].duration_ps):
            out[name] = DEFAULT
    return out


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


def pinned_spec(ws) -> tuple[str, StudySpec] | None:
    """The spec revision the study's mandate pins, (its path, the spec); None for a study
    started without one."""
    from myrmidon.core import mandate as mandates
    from myrmidon.core.study_spec import read_spec

    mandate = mandates.read_mandate(ws)
    for pin in mandate.system_pins if mandate is not None else []:
        if pin.path.startswith(SPEC_PINS) and ws.resolve(pin.path).is_file():
            return pin.path, read_spec(ws.resolve(pin.path))
    return None


def spec_view(ctx: ToolContext, detail: bool = False) -> str:
    """The table of the spec revision the mandate pins, as the approval shows it above the
    mandate (``detail``: as ``render_rows`` states it for the model and an auditor); empty
    for a study started without one."""
    held = pinned_spec(ctx.workspace)
    if held is None:
        return ""
    path, spec = held
    return f"SPEC          {path}\n\n{render_rows(spec_rows(ctx, spec), detail)}\n\n"
