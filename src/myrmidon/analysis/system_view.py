"""What one run simulated and how its system was prepared, read from that run's own inputs.

A run's view is bound to the files its first segment was submitted on and to what the ledger
recorded when they were made: the manifest its run input names, the calls that wrote the
files it read and the files those read in turn, the choices they settled and the checks
they reported. Nothing is read from the study as it stands now (the current mandate, the
current system files) or from the network; a value the run's own records do not hold is
stated unavailable (``NOT_RECORDED_FOR_RUN``), never filled in. It reads; it writes nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import EvidenceAvailability
from myrmidon.core.lineage import lineage, named_stage
from myrmidon.core.mandate import read_mandate
from myrmidon.core.manifest import read_manifest
from myrmidon.core.stage_run import StageRun
from myrmidon.engines.registry import adapter_with, adapters

#: why a value of a run's view is missing: the run's own records do not hold it
NOT_RECORDED = "NOT_RECORDED_FOR_RUN"


class SystemView(BaseModel):
    """One run's system: what it was meant to be, how it was made, what was simulated, the
    settings it ran with, and how much of each the run's records hold."""

    run_id: str
    stage: str
    manifest_digest: str = ""
    topology_ref: ArtifactRef | None = None
    structure_ref: ArtifactRef | None = None
    #: each state a preparation call settled: the choice, who settled it and how, and
    #: what the call found to differ between the sources of that state
    intended_states: list[dict] = Field(default_factory=list)
    #: the calls that made the run's inputs, oldest first: what each read and wrote, the
    #: checks it reported and the domains it reported as not checked
    preparation: list[dict] = Field(default_factory=list)
    #: what was simulated, as the run's manifest and run-input record state it
    simulated: dict[str, object] = Field(default_factory=dict)
    #: engine key -> requested (the mandate revision the run was submitted under),
    #: rendered (the run's own input file), observed (the run input's record)
    settings: dict[str, dict] = Field(default_factory=dict)
    availability: dict[str, EvidenceAvailability] = Field(default_factory=dict)


def _missing(what: str) -> EvidenceAvailability:
    return EvidenceAvailability(state="unavailable", reason_code=NOT_RECORDED,
                                reason=f"the run's own records hold no {what}")


def _available(*sources: ArtifactRef | None) -> EvidenceAvailability:
    return EvidenceAvailability(state="available", sources=[s for s in sources if s])


def run_input_record(ws, run_input: ArtifactRef | None) -> dict:
    """What the compile of a run input wrote beside it (``<run input>.myrmidon.json``);
    empty when it wrote nothing readable."""
    if run_input is None:
        return {}
    try:
        held = json.loads((Path(ws.root) / (run_input.path + ".myrmidon.json")).read_text())
    except (OSError, ValueError):
        return {}
    return held if isinstance(held, dict) else {}


def run_manifest(ws, run: StageRun) -> str:
    """The digest of the manifest ``run``'s run input was compiled against, as the run
    input's record states it; "" when it states none."""
    return str(run_input_record(ws, run.segments[0].file("run_input")).get("manifest") or "")


def system_view(ws, run: StageRun) -> SystemView:
    """The view of ``run`` (StageRun.resolve), read from its first segment's inputs."""
    first = run.segments[0]
    run_input, topology, structure = (first.file(r) for r in ("run_input", "topology",
                                                                "structure"))
    view = SystemView(run_id=run.run_id, stage=run.stage, topology_ref=topology,
                      structure_ref=structure)
    record = run_input_record(ws, run_input)
    view.manifest_digest = str(record.get("manifest") or "")
    view.preparation, view.intended_states = _prepared(ws, first.inputs)
    view.availability["preparation"] = (_available(*first.inputs) if view.preparation
                                        else _missing("call that made its inputs"))
    view.availability["intended_states"] = (
        _available(*first.inputs) if view.intended_states else _missing("settled state"))
    manifest = (read_manifest(Path(ws.root) / "system" / f"{view.manifest_digest}.system.json")
                if view.manifest_digest else None)
    if manifest is not None:
        view.simulated = {
            "components": [{"id": c.id, "molecule": c.molecule, "kind": c.kind,
                            "copies": c.copies, "atoms_per_copy": c.atoms_per_copy,
                            "charge": c.charge} for c in manifest.components],
            "n_atoms": manifest.n_atoms,
            "net_charge": (round(sum(c.charge * c.copies for c in manifest.components), 4)
                           if all(c.charge is not None for c in manifest.components)
                           else None),
            "box": manifest.box.model_dump() if manifest.box is not None else None}
    for key in ("restraints", "restrained_atoms"):
        if key in record:
            view.simulated[key] = record[key]
    engine = adapter_with("forcefield")
    if topology is not None and engine is not None and (Path(ws.root) / topology.path).is_file():
        fact = engine.forcefield(Path(ws.root) / topology.path)
        if fact is not None:
            view.simulated["forcefield"] = fact.value
    view.availability["simulated"] = (_available(run_input) if manifest is not None
                                      else _missing("manifest"))
    view.settings, view.availability["settings"] = _settings(ws, run, first, record)
    return view


def _prepared(ws, inputs) -> tuple[list[dict], list[dict]]:
    """The calls bound to no stage that wrote ``inputs`` or what those read, in ledger
    order, and the states they settled."""
    lin = lineage(ws)
    seen: dict[str, object] = {}
    todo = [a.sha256 for a in inputs]
    looked: set[str] = set()
    while todo:
        sha = todo.pop()
        if sha in looked:
            continue
        looked.add(sha)
        for ev in lin.writers.get(sha, ()):
            if ev.event_id not in seen:
                seen[ev.event_id] = ev
                todo += [a.sha256 for a in ev.inputs]
    order = {ev.event_id: n for n, ev in enumerate(ws.ledger.events())}
    calls = sorted((ev for ev in seen.values() if named_stage(ev) is None),
                   key=lambda ev: order.get(ev.event_id, -1))
    preparation, states = [], []
    for ev in calls:
        ids = [f.id for f in ev.findings]
        preparation.append({
            "event_id": ev.event_id, "tool": ev.tool,
            "inputs": [a.path for a in ev.inputs], "outputs": [a.path for a in ev.outputs],
            "checks": [i for i in ids if not i.endswith("_NOT_CHECKED")],
            "unchecked_domains": [i for i in ids if i.endswith("_NOT_CHECKED")]})
        for settled in ev.choices_settled:
            states.append({
                "event_id": ev.event_id, "choice_id": settled.choice_id,
                "chosen": settled.chosen, "by": settled.by, "said": settled.said,
                "protocol": getattr(settled, "protocol", ""),
                "disagreements": [i for i in ids if "DIFFERS" in i]})
    return preparation, states


def _settings(ws, run: StageRun, first, record: dict
              ) -> tuple[dict[str, dict], EvidenceAvailability]:
    """Each engine key of the run: rendered from the input file its first segment was
    submitted on, observed from its run input's record, requested from the mandate when the
    revision the run was submitted under is the one on disk."""
    rendered: dict[str, str] = {}
    sources = []
    for ref in first.inputs:
        path = Path(ws.root) / ref.path
        engine = next((a for a in adapters() if a.read_values is not None
                       and path.suffix in {sfx for _, sfx in a.renders.values()}), None)
        if engine is not None and path.is_file():
            rendered.update(engine.read_values(path))
            sources.append(ref)
    observed = {k: str(v) for k, v in (record.get("run_input") or {}).items()
                if isinstance(v, str | int | float)}
    submission = next((ev for ev in ws.ledger.events()
                       if ev.event_id == first.submission), None)
    mandate = read_mandate(ws)
    requested: dict[str, str] = {}
    if (mandate is not None and submission is not None and submission.mandate
            and submission.mandate == mandate.digest and (st := mandate.method.stage(run.stage))):
        requested = {k: str(v) for k, v in st.model_dump(exclude_none=True).items()
                     if isinstance(v, str | int | float) and k != "name"}
    keys = dict.fromkeys([*rendered, *observed, *requested])
    out = {key: {"requested": requested.get(key), "rendered": rendered.get(key),
                 "observed": observed.get(key),
                 "source": [s.path for s in sources] if key in rendered else []}
           for key in keys}
    return out, (_available(*sources) if sources else _missing("rendered engine input"))
