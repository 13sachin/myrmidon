"""What a protocol written over a planted system holds: the references it pins with their
atoms, the files an approval of its mandate binds, the stages it prices, the supplied seeds it
pins by their bytes, the comparisons and the guided design it holds to what they were when
their runs began, and the study it refuses to put to the researcher. No engine is called:
the system's manifest is planted beside it."""

import shutil
from dataclasses import replace

import pytest
from tests.conftest import (
    ACETONE,
    COMPLEX_GRO,
    COMPLEX_TOP,
    complex_manifest,
    planted_complex,
    planted_system,
    write_study,
)
from tests.conftest import COMPLEX_LOCKS as LOCKS
from tests.conftest import COMPLEX_STAGES as STAGES

from myrmidon.analysis.selection import protocol_selection
from myrmidon.core import mandate as mandates
from myrmidon.core.simulation import SimulationSpec, read_protocol
from myrmidon.orchestration.protocol import (
    ProtocolStatement,
    compiled,
    resolved_design,
    write_study_protocol,
)

QMMM_WRITE = {"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                              "coupling": {"scheme": "mimic"}},
              "stages": [{"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm",
                          "ensemble": "NVT", "temperature_k": 300, "steps": 100,
                          "qm_region": {"components": ["ligand"], "charge": 0,
                                        "padding_nm": 0.4}}]}


@pytest.fixture
def study(ws_ctx, engine):
    """A study holding the complex and its planted manifest; any engine call fails it."""
    ctx = replace(ws_ctx, process=engine)
    return ctx, planted_complex(ctx)


def _call(system, **params) -> dict:
    return {"question": "Equilibrate the complex and run 1 ns of production at 300 K",
            "ceiling_core_h": 500.0,
            "system_files": [{"path": system["structure"], "kind": "structure"},
                             {"path": system["topology"], "kind": "topology"}],
            "stages": STAGES, "locks": LOCKS, **params}


def _protocol(ctx, system, **params):
    """The call's protocol alone, the mandate's fields left out."""
    return write_study(ctx, {k: v for k, v in _call(system, **params).items()
                        if k not in ("question", "ceiling_core_h", "locks")})


def _approve(ws):
    mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                             via="terminal")


# (what the call adds to an honest study, the findings that say why it is refused). A study
# whose stages, references and locks do not bind together is never put to the researcher
UNBOUND = [
    {"stages": [*STAGES[:3], {**STAGES[3], "restraints": ["water"]}]},  # no water here
    {"locks": [{"said": "half a nanosecond",
                          "locks": {"production.duration_ps": 500}}]},
    {"locks": [{"said": "x", "locks": {"heat.duration_ps": 500}}]},
    {"locks": [{"said": "x", "locks": {"nvt.production_ns": 1}}]},
    # a stage runs on a parameter fit's topology or a system topology, not on another stage's
    {"stages": [*STAGES[:3], {**STAGES[3], "parameters_from": "em"}]},
    # a lock that contradicts its stage is refused, whether or not anything compiled reads it
    {"locks": [{"said": "the em as dynamics",
                          "locks": {"em.kind": "molecular_dynamics"}}]},
    # residues the selection's component does not have, by either numbering, select nothing
    {"selections": {"site": {"of": "protein", "residues": ["500-510"]}},
     "observables": {"RMSD": {"property": "rmsd", "target": "site",
                       "over": "production"}}},
    {"selections": {"site": {"of": "protein", "residues": ["A:ALA167"],
                             "numbering": "deposit"}}},
    {"stages": [{**s, "restraints": []} for s in STAGES], "locks": [],
     "observables": {"RMSD": {"property": "rmsd", "target": "Protein_chain_B#1",
                       "over": "production"}}},
    {"observables": {"pocket RMSD": {"property": "rmsd", "target": "pocket",
                       "over": "production"}}},
    {"observables": {"RMSD": {"property": "rmsd", "target": "ligand",
                       "over": "prod"}}},
    # a ramp needs a thermostat to carry it (GROMACS has none), and an earlier stage to ramp
    # from
    {"stages": [STAGES[0], {**STAGES[1], "temperature_k": {"to_k": 300}}, *STAGES[2:]],
     "locks": []},
    {**QMMM_WRITE, "locks": [], "stages": [
        {**QMMM_WRITE["stages"][0], "temperature_k": {"to_k": 300}},
        {**QMMM_WRITE["stages"][0], "name": "cool"}]},
    # a stage starts from an earlier stage, or itself to extend its run
    {**QMMM_WRITE, "locks": [], "stages": [
        {**QMMM_WRITE["stages"][0], "starts_from": "cool"},
        {**QMMM_WRITE["stages"][0], "name": "cool"}]},
    {"hamiltonian": QMMM_WRITE["hamiltonian"], "locks": [],
     "stages": [{"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm",
                 "ensemble": "NPT", "temperature_k": 300, "pressure_bar": 1, "steps": 100,
                 "qm_region": {"components": ["ligand"], "charge": 0}}]},
]


@pytest.mark.parametrize("change", UNBOUND)
def test_a_study_that_cannot_bind_is_refused_and_no_mandate_written(study, change):
    ctx, system = study
    obs = write_study(ctx, _call(system, **change))
    assert (obs.ok, obs.error.code, [f.id for f in obs.findings],
            mandates.read_mandate(ctx.workspace)) == (
        False, "MANDATE_STAGE", ["MANDATE_STAGE"], None)


@pytest.mark.parametrize("parameter", ["hamiltonian.qm.cutoff_ry", "hot.qm_region.padding_nm"])
def test_a_scan_over_another_parameter_than_frames_is_refused_before_it_is_priced(
        study, parameter):
    """Only a scan over frames is run: any other would be priced per value and run once."""
    ctx, system = study
    stage = {**QMMM_WRITE["stages"][0], "scan": {"parameter": parameter, "values": [70, 90]}}
    obs = _protocol(ctx, system, **{**QMMM_WRITE, "stages": [stage], "locks": []})
    assert (obs.ok, obs.error.code, read_protocol(ctx.workspace)) == (
        False, "SCAN_PARAMETER_UNSUPPORTED", None)


def test_every_reference_is_pinned_with_the_atoms_it_holds_and_recorded_as_produced(study):
    ctx, system = study
    written = _protocol(ctx, system)
    held = read_protocol(ctx.workspace)
    outputs = {a.path: a.sha256 for a in written.artifacts}
    assert (held.system.manifest.digest, {k: p.atoms for k, p in held.system.resolved.items()},
            {p.path: outputs.get(p.path) for p in held.system.pins()}) == (
        written.manifest["digest"], {"protein": 2, "ligand": 2},
        {p.path: p.sha256 for p in held.system.pins()})


def test_an_inline_qm_selection_is_pinned_for_a_later_stages_selection(study):
    from myrmidon.core.manifest import SelectionDefinition

    ctx, system = study
    spec = SelectionDefinition(of="ligand", atoms="heavy")
    stage = {**QMMM_WRITE["stages"][0], "qm_region": {
        "components": [spec.model_dump(mode="json")], "charge": 0, "padding_nm": 0.4}}
    obs = write_study(ctx, _call(system, **{**QMMM_WRITE, "stages": [stage]}, locks=[]))
    assert obs.ok, obs.error
    assert protocol_selection(ctx, read_protocol(ctx.workspace), spec).definition == spec


def test_the_force_field_left_unstated_is_read_from_the_topology(study):
    ctx, system = study
    write_study(ctx, _call(system, hamiltonian=None))
    assert read_protocol(ctx.workspace).hamiltonian.mm == "amber"


# (what the call states, the stages left unpriced, the stage priced before any run): a
# coupled stage with no length is named, and a selected region is priced before it is
# partitioned, from the method rather than a measured pace
PRICED = [
    ({"stages": [*STAGES, {"name": "qmmm", "kind": "energy_minimization", "regime": "qmmm",
                           "qm_region": {"components": ["ligand"], "charge": 0}}]},
     ["qmmm"], "production"),
    ({**QMMM_WRITE, "locks": []}, [], "hot"),
]


@pytest.mark.parametrize("change,unpriced,priced", PRICED)
def test_the_estimate_names_the_stages_it_cannot_price(study, change, unpriced, priced):
    ctx, system = study
    assert write_study(ctx, _call(system, **change)).ok
    comp = compiled(ctx, read_protocol(ctx.workspace))
    price = comp.prices[priced]
    assert (comp.unpriced, comp.estimate_core_h > 0, price.core_h is not None,
            price.measured) == (unpriced, True, True, False)


def test_a_stages_own_partition_is_not_the_system_a_later_write_resizes_under(study):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ctx, system = study
    ws = ctx.workspace
    stage = {**QMMM_WRITE["stages"][0], "steps": 100}
    assert write_study(ctx, _call(system, **{**QMMM_WRITE, "locks": [], "stages": [stage]})).ok
    _approve(ws)
    wrote = ws.stage("hot")
    (wrote / "cpmd.inp").write_text("&CPMD\n&END\n")
    (wrote / "sele.dat").write_text("add id 1\n")
    ws.ledger.append(ProvenanceEvent(
        tool="qm_region", params={"stage": "hot"},
        outputs=[ArtifactRef.from_path(wrote / "cpmd.inp", "cpmd_input", root=ws.root),
                 ArtifactRef.from_path(wrote / "sele.dat", "qm_selection", root=ws.root)]))
    resized = write_study_protocol(ctx, ProtocolStatement.model_validate(
        {"stages": [{**stage, "steps": 400}]}))
    assert (resized.ok, mandates.holding(ws) is not None,
            [f.kind for f in read_protocol(ws).system.files]) == (
        True, True, ["structure", "topology"])


# (the file of the QM selection's that the study's QM selection is, whether the call states
# it or the held protocol carries it, why it is refused): the selection's index names the same
# atoms as its sele.dat, but a run reads a selection as commands; a held protocol's files
# stood when it was written, so a call that re-times its stages is not refused for them
SELECTION_KINDS = [("qm_selection", True, None),
                   ("index", True, "MANDATE_SYSTEM_FILE_KIND_MISMATCH"),
                   ("index", False, None)]


@pytest.mark.parametrize("wrote_as,stated,code", SELECTION_KINDS)
def test_a_file_the_study_wrote_is_its_system_only_as_the_kind_it_was_written(
        ws_ctx, wrote_as, stated, code):
    from tests.conftest import QM_HAMILTONIAN, _qmmm, coupled_study

    from myrmidon.core.simulation import SystemFile, write_protocol

    coupled_study(ws_ctx, [_qmmm("first")])
    ws = ws_ctx.workspace
    selected = next(ev for ev in ws.ledger.events() if ev.tool == "qm_region" and ev.ok)
    path = next(a.path for a in selected.outputs if a.role == wrote_as)
    held = read_protocol(ws)
    files = [{"path": f.path, "kind": f.kind} for f in held.system.files
             if f.kind in ("structure", "topology")] + [{"path": path, "kind": "qm_selection"}]
    if stated:
        call = {"system_files": files, "hamiltonian": QM_HAMILTONIAN}
    else:
        write_protocol(ws, held.model_copy(update={"system": held.system.model_copy(update={
            "files": [SystemFile(**f) for f in files]})}))
        call = {"stages": [_qmmm("first", steps=20)]}
    obs = write_study_protocol(ws_ctx, ProtocolStatement.model_validate(call))
    assert (obs.ok, obs.error.code if obs.error else None) == (code is None, code)


def test_the_discovery_cache_beside_the_topology_is_not_what_an_approval_binds(study):
    ctx, system = study
    ws = ctx.workspace
    write_study(ctx, _call(system))
    _approve(ws)
    ws.resolve(system["topology"] + ".system.json").write_text("{}")
    assert (mandates.holding(ws) is not None,
            mandates.pinned_changes(ws, mandates.read_mandate(ws))) == (True, [])


def test_editing_a_file_the_topology_includes_lapses_the_approval(ws_ctx, engine):
    """The complex with its ligand's molecule in a file of its own the topology includes."""
    ctx = replace(ws_ctx, process=engine)
    ws = ctx.workspace
    stage = ws.stage("input")
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    head, ligand = COMPLEX_TOP.split("[ moleculetype ]\nJZ4")
    ligand, rest = ligand.split("[ system ]")
    (stage / "jz4.itp").write_text("[ moleculetype ]\nJZ4" + ligand)
    system = planted_system(ctx, complex_manifest(),
                            head + '#include "jz4.itp"\n\n[ system ]' + rest, COMPLEX_GRO)
    write_study(ctx, _call(system))
    _approve(ws)
    (stage / "jz4.itp").write_text((stage / "jz4.itp").read_text() + "\n")
    assert mandates.holding(ws) is None


def test_a_system_adopted_from_an_earlier_study_records_where_it_came_from(ws_ctx, engine):
    """Named <study>/<path>: an earlier study of the same project."""
    from myrmidon.core.workspace import Workspace
    from myrmidon.engines.facts import manifest_location

    ws = ws_ctx.workspace
    earlier = Workspace.create(ws.root.parent / "equil", "equil", origin=ws.origin)
    system = planted_complex(replace(ws_ctx, workspace=earlier, process=engine))
    adopted = {kind: f"equil/{path}" for kind, path in system.items()}
    top = earlier.resolve(system["topology"])  # its manifest, where this study keeps a copy
    kept = manifest_location(ws, top)
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(top.with_name(top.name + ".system.json"), kept)
    write_study(replace(ws_ctx, process=engine), _call(adopted))
    assert {f.kind: f.source for f in read_protocol(ws).system.files
            if f.kind != "itp"} == adopted


def test_a_compiled_seed_is_written_without_a_manifest_and_kept_on_revision(ws_ctx):
    from myrmidon.core.mandate import compute_digest, read_mandate, record_approval

    ws = ws_ctx.workspace
    (ws.root / "source.inp").write_text("opaque scientific bytes\n")
    (ws.root / "source.tpr").write_bytes(b"compiled bytes")
    obs = write_study(ws_ctx, {"question": "run supplied input", "ceiling_core_h": 2, "stages": [{
        "name": "supplied", "kind": "task", "regime": "qmmm", "seed": {"files": [
            {"source": "source.inp", "destination": "input.inp", "role": "cpmd_input"},
            {"source": "source.tpr", "destination": "run.tpr", "role": "tpr"}]}}]})
    assert obs.ok, obs.summary
    held, spec = read_mandate(ws), read_protocol(ws)
    seeded = spec.stages[0].seed.files
    assert (held.status, spec.system.manifest, spec.system.files,
            {file.role for file in seeded}, [p.path for p in held.system_pins]) == (
        "ready", None, [], {"cpmd_input", "tpr"}, [f.pin.path for f in seeded])
    record_approval(ws, held, approver="researcher", via="terminal")
    (ws.root / "source.inp").write_text("external source changed")
    assert compute_digest(ws, held) == held.digest
    revised = write_study(ws_ctx, {"revise": True, "reason": "new ceiling", "ceiling_core_h": 3})
    assert revised.ok, revised.summary
    assert read_protocol(ws).stages[0].seed.files == seeded


# (the seed file's source, the pin the call states for it, the code it is refused with): a
# source that is not there, whose bytes are not the pin's, or outside what the session reads
# is refused and nothing is written
SEED_REFUSED = [
    ("absent", None, "SEED_INPUT_UNRESOLVED"),
    ("first", {"path": "first", "sha256": "0" * 64}, "SEED_INPUT_UNRESOLVED"),
    ("../outside", None, "ACCESS_OUTSIDE_SESSION"),
]


@pytest.mark.parametrize("source,pin,code", SEED_REFUSED)
def test_a_seed_source_that_is_not_its_pin_is_refused(ws_ctx, source, pin, code):
    from myrmidon.core.access import SessionPolicy

    ws = ws_ctx.workspace
    (ws.root / "first").write_bytes(b"first bytes")
    (ws.root.parent / "outside").write_bytes(b"not authorized")
    ws_ctx.policy = SessionPolicy(study=ws.root.resolve())
    obs = write_study_protocol(ws_ctx, ProtocolStatement.model_validate({"stages": [{
        "name": "first", "kind": "task", "seed": {"files": [{
            "source": source, "destination": "input", "role": "mdp", "pin": pin}]}}]}))
    assert (obs.error.code, read_protocol(ws)) == (code, None)


def test_seed_files_of_two_stages_remain_independent(ws_ctx):
    ws = ws_ctx.workspace
    stages = []
    for name in ("first", "second"):
        (ws.root / name).write_bytes(name.encode())
        stages.append({"name": name, "kind": "task", "regime": "mm",
            "seed": {"files": [{"source": name, "destination": "same.mdp", "role": "mdp"}]}})
    obs = write_study(ws_ctx, {"question": "supplied stages", "ceiling_core_h": 2,
                               "stages": stages})
    assert obs.ok, obs.summary
    pins = [stage.seed.files[0].pin for stage in read_protocol(ws).stages]
    assert [ws.resolve(pin.path).read_bytes() for pin in pins] == [b"first", b"second"]


def _matched(start: str, **more) -> dict:
    return {"id": start, "independence": "independent_conformer",
            "stages": {arm: f"{arm}_{start}" for arm in ("prot", "deprot")}, **more}


def _write(ctx, call: dict, system: dict | None = None):
    """The protocol written from ``call``, over ``system``'s files where given."""
    files = [{"path": path, "kind": kind} for kind, path in (system or {}).items()]
    return write_study_protocol(ctx, ProtocolStatement.model_validate(
        {**call, **({"system_files": files} if files else {})}))


def _compared(starts: list[dict], **stated) -> dict:
    """A protocol_write call comparing two arms run from each of ``starts``, each arm of a
    start a production stage of its own, with one follow-up start allowed."""
    return {"stages": [*STAGES[:3], *(
        {**STAGES[3], "name": name, "starts_from": "npt"}
        for start in starts for name in start["stages"].values())],
        "comparisons": {"state": {
            "hypothesis": "the protonated arm holds the near-attack geometry more often",
            "competing_explanation": "the arms differ by the conformer each started from",
            "observable": "nac", "arms": ["prot", "deprot"], "matched_starts": starts,
            "allowed_followups": [{"id": "independent_start",
                                   "trigger": "one paired start is no interval"}],
            **stated}}}


A, C = _matched("a"), _matched("c", followup="independent_start")
B = _matched("b", followup="independent_start")
#: a criteria set as a study spec resolves it
JUDGED = {"criteria": {"name": "reporting", "version": 1, "criteria": {"min_effective_samples": {
    "value": 20, "governs": {"claims": ["within_state"]}}}}}

# (whether a run of start a was submitted, the writes made after the first; each write's
# refusal as (code, reason), None where it is written; the follow-up each matched start is
# left stating; the version of the criteria set the protocol holds, None where none). Before
# a run the design is free; after one it stands, one start is added as a follow-up the
# comparison allows, and a second is not. The criteria set is written whenever it is stated,
# and the protocol holds the last one written
FROZEN = [
    (False, [JUDGED], [None], [""], 1),
    (True, [JUDGED, {"criteria": {**JUDGED["criteria"], "version": 2}}], [None, None], [""], 2),
    (False, [_compared([A], observable="distance")], [None], [""], None),
    (True, [_compared([A], contrast="deprot_minus_prot")],
     [("COMPARISON_FROZEN", "design_changed")], [""], None),
    (True, [_compared([A], observable="distance")],
     [("COMPARISON_FROZEN", "design_changed")], [""], None),
    (True, [_compared([{**A, "independence": "shared_start"}])],
     [("COMPARISON_FROZEN", "design_changed")], [""], None),
    (True, [{"comparisons": {}}], [("COMPARISON_FROZEN", "design_changed")], [""], None),
    (True, [_compared([A, _matched("b")])],
     [("COMPARISON_FROZEN", "design_changed")], [""], None),
    (True, [_compared([A, B]), _compared([A, _matched("b")])],
     [None, ("COMPARISON_FROZEN", "design_changed")], ["", "independent_start"], None),
    (True, [_compared([A, B]), _compared([A, B]), _compared([A, B, C])],
     [None, None, ("COMPARISON_BRANCH_EXHAUSTED", "second_followup")],
     ["", "independent_start"], None),
    (True, [_compared([A, B, C])],
     [("COMPARISON_BRANCH_EXHAUSTED", "second_followup")], [""], None),
]


@pytest.mark.parametrize("ran,writes,refused,followups,version", FROZEN)
def test_a_comparison_stands_once_run_and_takes_one_followup_start(
        study, ran, writes, refused, followups, version):
    from myrmidon.core.provenance import ProvenanceEvent

    ctx, system = study
    ws = ctx.workspace
    assert _write(ctx, _compared([A]), system).ok
    if ran:
        submitted = ws.ledger.append(ProvenanceEvent(tool="stage_run",
                                                     knowledge_refs=["stage:prot_a"]))
        ws.ledger.append(ProvenanceEvent(tool="job_collect",
                                         knowledge_refs=[f"collects:{submitted}"]))

    written = [_write(ctx, call) for call in writes]

    held = read_protocol(ws)
    assert ([(obs.error.code, obs.findings[0].details["reason"]) if not obs.ok else None
             for obs in written],
            [s.followup for s in held.comparisons["state"].matched_starts],
            held.criteria.version if held.criteria else None) == (
        refused, followups, version)


ARMS = ("prot", "deprot")
RMSD = {"property": "rmsd", "target": "ligand"}
PAIRS = {"property": "pair_distance", "pairs": {
    "near": [{"of": "protein", "name": "CB"}, {"of": "ligand", "name": "C1"}],
    "far": [{"of": "protein", "name": "CA"}, {"of": "ligand", "name": "C1"}]}}
SCRIPTED = {"tool": "script_run"}
#: the pairs one arm names as its own, under the same labels: another atom for the first end
SHIFTED = {**PAIRS, "pairs": {**PAIRS["pairs"], "near": [
    {"of": "protein", "name": "CA"}, {"of": "ligand", "name": "C1"}]}}


def _effect(kind: str = "chemical_state_comparison", **stated) -> dict:
    """A design of the effect between the two arms of ``_compared([A])``, each arm read by
    the deliverable named after it over its stage of start a."""
    return {"kind": kind, "comparison": "state", "bindings": {"a": {
        arm: {"stage": f"{arm}_a", "deliverable": f"primary_{arm}"} for arm in ARMS}}, **stated}


def _one_state(*primary: dict, **stated) -> dict:
    """A design of the protonated state alone, read over its one production stage."""
    return {"kind": "single_state", "state": "prot", "production": ["prot_a"],
            "primary": list(primary) or [{"stage": "prot_a", "deliverable": "primary_prot"}],
            **stated}


def _designed(design: dict | None, coupled: tuple = ("prot_a", "deprot_a"),
              measured: dict = RMSD, **stated) -> dict:
    """A protocol_write call of ``_compared([A])`` stating ``design``: classical
    conditioning, then each arm's stage, those in ``coupled`` sampled with the coupled
    Hamiltonian, and ``measured`` declared over each arm's stage as ``primary_<arm>``."""
    call = _compared([A])
    return {**call, "hamiltonian": QMMM_WRITE["hamiltonian"], "active_site": design,
            "stages": [{**QMMM_WRITE["stages"][0], "name": s["name"], "starts_from": "npt"}
                       if s["name"] in coupled else s for s in call["stages"]],
            "observables": {f"primary_{arm}": {**measured, "over": f"{arm}_a"}
                            for arm in ARMS}, **stated}


def _bindings(**arms) -> dict:
    """Start a's bindings, each arm's stated otherwise by ``arms``."""
    stated = _effect()["bindings"]["a"]
    return {"a": {arm: {**stated[arm], **arms.get(arm, {})} for arm in ARMS}}


def _observables(**arms) -> dict:
    """The RMSD each arm is read by, each arm's stated otherwise by ``arms``."""
    return {f"primary_{arm}": {**RMSD, "over": f"{arm}_a", **arms.get(arm, {})}
            for arm in ARMS}


COMPARED = _compared([A])["comparisons"]["state"]

# (a protocol_write call stating a guided design; why the design is refused, by reason; the
# quantity and unit each primary binding resolved to where it is written). One state needs
# coupled production and no classical arm; an effect needs each arm of each matched start
# bound to one declared measurement of one observable on the stage that start runs it on,
# and arms whose Hamiltonians are the ones its kind compares
DESIGNS = [
    (_designed(_effect()), [], [("rmsd", "Å")] * 2),
    (_designed(_effect("classical_baseline_comparison"), coupled=("prot_a",)), [],
     [("rmsd", "Å")] * 2),
    (_designed(_one_state(), coupled=("prot_a",), comparisons={}), [], [("rmsd", "Å")]),
    (_designed(_effect(bindings=_bindings(prot={"quantity": "near"},
                                          deprot={"quantity": "near"})), measured=PAIRS),
     [], [("near", "Å")] * 2),
    (_designed(_effect(bindings=_bindings(prot={"quantity": "gap", "unit": "Å"},
                                          deprot={"quantity": "gap", "unit": "Å"})),
               measured=SCRIPTED), [], [("gap", "Å")] * 2),
    (_designed(_effect(bindings=_bindings(prot={"quantity": "near"},
                                          deprot={"quantity": "near"})),
               observables={**_observables(), "primary_prot": {**PAIRS, "over": "prot_a"},
                            "primary_deprot": {**SHIFTED, "over": "deprot_a"}}),
     [], [("near", "Å")] * 2),
    (_designed(_effect("classical_baseline_comparison", bindings=_bindings(
        prot={"quantity": "near"}, deprot={"quantity": "near"})), coupled=("prot_a",),
        observables={**_observables(), "primary_prot": {**PAIRS, "over": "prot_a"},
                     "primary_deprot": {**SHIFTED, "over": "deprot_a"}}),
     ["definition_mismatch"], []),
    (_designed(_effect(), measured=SCRIPTED), ["measurement_undeclared"], []),
    (_designed(_effect(), coupled=("prot_a",)), ["regime_mismatch"], []),
    (_designed(_effect("classical_baseline_comparison")), ["regime_mismatch"], []),
    (_designed(_one_state(), coupled=("deprot_a",), comparisons={}), ["regime_mismatch"], []),
    (_designed(_effect(), comparisons={}), ["comparison_unknown"], []),
    (_designed(_effect(bindings={"a": {"prot": _bindings()["a"]["prot"]}})),
     ["binding_missing"], []),
    (_designed(_effect(bindings={**_bindings(), "z": _bindings()["a"]})),
     ["binding_unmatched"], []),
    (_designed(_one_state(production=["prot_a", "deprot_a"]), comparisons={}),
     ["binding_missing"], []),
    (_designed(_effect(bindings=_bindings(prot={"stage": "npt"}))), ["stage_mismatch"], []),
    (_designed(_effect(), observables=_observables(prot={"over": "npt"})),
     ["stage_mismatch"], []),
    (_designed(_one_state({"stage": "npt", "deliverable": "primary_prot"}), comparisons={}),
     ["binding_missing", "stage_mismatch"], []),
    (_designed(_effect(bindings=_bindings(prot={"deliverable": "primary_prot, pocket"}))),
     ["prose_list"], []),
    (_designed(_effect(), comparisons={"state": {**COMPARED, "observable": "nac, rmsd"}}),
     ["prose_list"], []),
    (_designed(_effect(bindings=_bindings(prot={"deliverable": "pocket"}))),
     ["deliverable_unknown"], []),
    (_designed(_one_state(*[{"stage": "prot_a", "deliverable": "primary_prot"}] * 2),
               comparisons={}), ["ambiguous_binding"], []),
    (_designed(_effect(), measured=PAIRS), ["quantity_ambiguous"], []),
    (_designed(_effect(bindings=_bindings(prot={"quantity": "gap"}))),
     ["quantity_unknown"], []),
    (_designed(_effect(bindings=_bindings(prot={"unit": "nm"}))), ["unit_mismatch"], []),
    (_designed(_effect(), observables=_observables(deprot={"target": "protein"})),
     ["definition_mismatch"], []),
    (_designed(_effect(meaningful_effect=0.2),
               comparisons={"state": {**COMPARED, "meaningful_effect": 0.1}}),
     ["effect_mismatch"], []),
]


@pytest.mark.parametrize("call,reasons,bound", DESIGNS)
def test_a_guided_design_binds_each_primary_measurement_before_its_protocol_is_written(
        study, call, reasons, bound):
    ctx, system = study
    obs = _write(ctx, call, system)
    resolved = getattr(obs, "active_site", None) or {"bindings": []}
    assert (sorted({f.details["reason"] for f in obs.findings
                    if f.id == "ACTIVE_SITE_DESIGN_UNRESOLVED"}),
            [(b["quantity"], b["unit"]) for b in resolved["bindings"]],
            read_protocol(ctx.workspace) is None) == (reasons, bound, bool(reasons))


# (the design the study holds; whether a production run it reads was submitted; a later
# write; the refusal's fields, None where it is written; whether the protocol then states a
# design). A write that leaves the design out keeps it, as does one stating none under the
# field of another kind's design; stating none removes it only before a run; once a run
# was submitted the design and the primary bindings of that start stand,
# a stage's length and the same binding spelled out are still written
HELD_DESIGNS = [
    (_effect(), False, {"system_description": "the complex, restated"}, None, True),
    (_effect(), False, {"active_site": None}, None, False),
    (_effect(), True, {"system_description": "the complex, restated"}, None, True),
    (_effect(), True, {"stages": [{**s, "steps": 400} if s["name"] == "prot_a" else s
                                  for s in _designed(None)["stages"]]}, None, True),
    (_effect(), True, {"active_site": _effect(bindings=_bindings(
        prot={"quantity": "rmsd", "unit": "Å"}))}, None, True),
    (_effect(), True, {"active_site": None},
     ["kind", "comparison", "bindings"], True),
    (_effect(), True, {"active_site": _effect(expected_sign="negative")},
     ["expected_sign"], True),
    (_effect(), True, {"active_site": _effect(bindings=_bindings(
        prot={"deliverable": "other_prot"}))}, ["bindings"], True),
    (_one_state(), True, {"active_site": _one_state(state="apo")}, ["state", "bindings"],
     True),
    (_effect(), False, {"cryoem_pose": None}, None, True),
    (_effect(), True, {"cryoem_pose": None}, None, True),
]


@pytest.mark.parametrize("design,ran,write,frozen,designed", HELD_DESIGNS)
def test_a_guided_design_is_kept_by_a_partial_write_and_stands_once_production_ran(
        study, design, ran, write, frozen, designed):
    from myrmidon.core.provenance import ProvenanceEvent

    ctx, system = study
    ws = ctx.workspace
    held = _designed(design, observables={**_observables(),
                                          "other_prot": {**RMSD, "atoms": "all",
                                                         "over": "prot_a"}})
    assert _write(ctx, held, system).ok
    for _ in range(ran):
        submitted = ws.ledger.append(ProvenanceEvent(tool="stage_run",
                                                     knowledge_refs=["stage:prot_a"]))
        ws.ledger.append(ProvenanceEvent(tool="job_collect",
                                         knowledge_refs=[f"collects:{submitted}"]))

    obs = _write(ctx, write)

    assert ((obs.error.code, obs.findings[0].details["fields"]) if not obs.ok else None,
            read_protocol(ws).design_of("qmmm") is not None) == (
        ("ACTIVE_SITE_DESIGN_FROZEN", frozen) if frozen else None, designed)


# (whether the study's protocol file states no schema, as one written before the file stated
# any; the schema and the key of the design the file states after a later write): a study
# keeps the layout its protocol was first written in, so its bytes change only by what a
# write states
@pytest.mark.parametrize("unversioned,schema,field", [
    (False, 2, "workflow"),
    (True, None, "active_site"),
])
def test_a_study_keeps_the_layout_its_protocol_file_was_first_written_in(
        study, unversioned, schema, field):
    import yaml

    from myrmidon.core.simulation import write_protocol
    from myrmidon.core.workspace import PROTOCOL_FILE

    ctx, system = study
    ws = ctx.workspace
    assert _write(ctx, _designed(_one_state(), observables=_observables()), system).ok
    for _ in range(unversioned):
        write_protocol(ws, read_protocol(ws).model_copy(update={"schema_version": None}))

    assert _write(ctx, {"system_description": "the complex, restated"}).ok

    on_file = yaml.safe_load((ws.root / PROTOCOL_FILE).read_text())
    assert (on_file.get("schema"), [key for key in ("workflow", "active_site")
                                    if key in on_file]) == (schema, [field])


def _legacy(observable: str, declared: dict[str, str], shared: bool = False
            ) -> SimulationSpec:
    """A protocol comparing two arms from starts a and b with no design stated, its
    measurements named ``declared`` (name -> stage); ``shared``: both starts run the
    protonated arm on one stage."""
    stage = {"kind": "molecular_dynamics", "ensemble": "NVE", "steps": 10}
    starts = [{"id": start, "independence": "independent_conformer",
               "stages": {"prot": "prot_a" if shared else f"prot_{start}",
                          "deprot": f"deprot_{start}"}} for start in "ab"]
    return SimulationSpec.model_validate({
        "stages": [{**stage, "name": f"{arm}_{start}"} for arm in ARMS for start in "ab"],
        "observables": {name: {"property": "potential_energy", "over": over}
                        for name, over in declared.items()},
        "comparisons": {"state": {**COMPARED, "observable": observable,
                                  "matched_starts": starts, "allowed_followups": []}}})


_FULL = {f"nac_{arm}_{start}": f"{arm}_{start}" for arm in ARMS for start in "ab"}

# (the comparison's observable, the deliverables declared by stage, the measurements only
# the ledger records, whether two starts share a stage; the deliverable each start and arm
# resolved to, why the rest did not). The fully qualified name is taken before the arm's,
# the arm's before the bare one, each only over the stage the start designates
LEGACY_NAMES = [
    ("nac", _FULL, [], False, list(_FULL), []),
    ("nac", {**_FULL, "nac_prot": "prot_a"}, [("nac", "prot_a")], False, list(_FULL), []),
    ("nac", {k: v for k, v in _FULL.items() if k != "nac_prot_a"} | {"nac_prot": "prot_a"},
     [("nac", "prot_a")], False, ["nac_prot", *list(_FULL)[1:]], []),
    ("nac", {k: v for k, v in _FULL.items() if k != "nac_prot_a"}, [("nac", "prot_a")],
     False, ["nac", *list(_FULL)[1:]], []),
    ("nac", {**_FULL, "nac_prot_a": "deprot_a"}, [("nac", "deprot_b")], False,
     list(_FULL)[1:], ["binding_missing"]),
    ("nac, rmsd", _FULL, [], False, [], ["prose_list"] * 4),
    ("nac", {k: v for k, v in _FULL.items() if "deprot" in k}, [("nac", "prot_a")], True,
     ["nac", "nac", "nac_deprot_a", "nac_deprot_b"], ["ambiguous_binding"] * 2),
]


@pytest.mark.parametrize("observable,declared,measured,shared,bound,reasons", LEGACY_NAMES)
def test_a_comparison_without_a_design_resolves_by_name_on_its_designated_stage_only(
        observable, declared, measured, shared, bound, reasons):
    spec = _legacy(observable, declared, shared)
    written = spec.model_dump(mode="json")
    design = resolved_design(spec, "state", measured)
    assert (design["guided"], sorted(b["deliverable"] for b in design["bindings"]),
            [u["reason"] for u in design["unresolved"]], spec.model_dump(mode="json")) == (
        False, sorted(bound), reasons, written)


ATTACK = {"kind": "nucleophilic_attack", "donor": "protein CB", "acceptor": "ligand C1"}
ATTACKING = {"kind": "nucleophilic_attack", "donor": 2, "acceptor": 3}


# (a call stating the atoms that react, of a comparison or of one state's design; what they
# are resolved under; the refusal, None where it is written with the atoms resolved)
@pytest.mark.parametrize("call,under,code,resolved", [
    (_compared([A], roles=ATTACK), "state", None, {"prot": ATTACKING, "deprot": ATTACKING}),
    (_compared([A], roles={**ATTACK, "acceptor": "ligand C9"}), "state",
     "REACTION_ROLE_UNRESOLVED", None),
    (_designed(_one_state(roles=ATTACK), coupled=("prot_a",), comparisons={}), "active_site",
     None, {"prot": ATTACKING}),
    (_designed(_one_state(roles={**ATTACK, "acceptor": "ligand C9"}), coupled=("prot_a",),
               comparisons={}), "active_site", "REACTION_ROLE_UNRESOLVED", None),
])
def test_the_reaction_roles_stated_are_resolved_before_the_protocol_is_written(
        study, call, under, code, resolved):
    ctx, system = study
    obs = _write(ctx, call, system)
    assert (obs.error.code if obs.error else None, (obs.reaction_roles or {}).get(under),
            read_protocol(ctx.workspace) is None) == (code, resolved, code is not None)


CALIBRATION = {"targets": ["LIG"], "net_charge": 0,
               "applicability": "the ligand in its one bound pose and protonation state",
               "endpoint": {"atoms": "target_heavy", "metric": "force_rmse",
                            "required_improvement": 0.1},
               "stages": ["charges", "bonded"],
               "non_regression": [{"observable": "pose", "max_change": 0.5, "unit": "Å",
                                   "direction": "gain"}]}
_RELATIVE = {**CALIBRATION, "endpoint": {**CALIBRATION["endpoint"],
                                         "metric": "relative_force_rmse"}}

# (whether a reference dataset was assembled, a later write; its refusal (code, the fields
# it names), None where it is written; the calibration design the study then holds). A
# write that leaves the design out keeps it; before a dataset it may change, once one was
# assembled it stands whole; a bound names an observable of the protocol
HELD_CALIBRATIONS = [
    (False, {"system_description": "the complex, restated"}, None, CALIBRATION),
    (False, {"force_matching": _RELATIVE}, None, _RELATIVE),
    (True, {"system_description": "the complex, restated"}, None, CALIBRATION),
    (True, {"force_matching": _RELATIVE}, ("FORCE_MATCHING_DESIGN_FROZEN", ["endpoint"]),
     CALIBRATION),
    (True, {"force_matching": None}, ("FORCE_MATCHING_DESIGN_FROZEN", [
        "targets", "net_charge", "multiplicity", "applicability", "endpoint", "stages",
        "non_regression", "split"]), CALIBRATION),
    (False, {"force_matching": {**CALIBRATION, "non_regression": [
        {"observable": "contact", "max_change": 1.0}]}}, ("MANDATE_STAGE", None), CALIBRATION),
]


@pytest.mark.parametrize("assembled,write,refusal,held", HELD_CALIBRATIONS)
def test_a_calibration_design_is_kept_by_a_partial_write_and_stands_once_data_are_assembled(
        study, assembled, write, refusal, held):
    from myrmidon.core.fitting import DatasetSummary
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import ForceMatchingDesign

    ctx, system = study
    ws = ctx.workspace
    assert _write(ctx, {"stages": STAGES, "force_matching": CALIBRATION,
                        "observables": {"pose": {**RMSD, "over": "production"}}}, system).ok
    if assembled:
        ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=DatasetSummary(
            name="d", reference="r", trajectory="t", topology="p", coords="c", selection="s",
            index="i", parameters="m", frames=0, training_frames=[], held_out_frames=[])))

    obs = _write(ctx, write)

    fields = (obs.findings[0].details or {}).get("fields") if not obs.ok else None
    assert ((obs.error.code, fields) if not obs.ok else None,
            read_protocol(ws).force_matching) == (refusal,
                                                  ForceMatchingDesign.model_validate(held))


_POSE_STAGES = [{**STAGES[3], "name": name, "starts_from": start} for name, start in (
    ("A_on", "npt"), ("A_off", "A_on"), ("B_on", "npt"), ("B_off", "B_on"))]
POSE_SCREEN = {"ligand": "ligand", "pocket": "protein",
               "candidates": {"A": {"refine": "A_on", "release": ["A_off"]},
                              "B": {"refine": "B_on", "release": ["B_off"]}},
               "maps": "half_maps", "work_map": "maps/half1.mrc",
               "reserved_map": "maps/half2.mrc"}
_LOOSER = {**POSE_SCREEN, "work_map": "maps/half0.mrc"}

# (whether a candidate's stage was submitted, a later write; the refusal's fields, None where
# it is written; the pose screen the study then holds). A write that leaves the screen out
# keeps it; before a submission it may change, once a candidate ran it stands
HELD_POSE_SCREENS = [
    (False, {"cryoem_pose": _LOOSER}, None, _LOOSER),
    (True, {"cryoem_pose": _LOOSER}, ["work_map"], POSE_SCREEN),
    (True, {"system_description": "the complex, restated"}, None, POSE_SCREEN),
    (True, {"cryoem_pose": POSE_SCREEN}, None, POSE_SCREEN),
]


@pytest.mark.parametrize("submitted,write,frozen,held", HELD_POSE_SCREENS)
def test_a_ligand_placement_is_kept_by_a_partial_write_and_stands_once_a_candidate_is_submitted(
        study, submitted, write, frozen, held):
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.workflows.ligand_placement.spec import CryoEMPoseDesign

    ctx, system = study
    ws = ctx.workspace
    stages = {"stages": [*STAGES[:3], *_POSE_STAGES]}
    assert _write(ctx, {**stages, "cryoem_pose": POSE_SCREEN}, system).ok
    for _ in range(submitted):
        run = ws.ledger.append(ProvenanceEvent(tool="stage_run",
                                               knowledge_refs=["stage:A_on"]))
        ws.ledger.append(ProvenanceEvent(tool="job_collect", knowledge_refs=[f"collects:{run}"]))

    obs = _write(ctx, {**stages, **write})

    assert ((obs.error.code, obs.findings[0].details["fields"]) if not obs.ok else None,
            read_protocol(ws).design_of("ligand_placement")) == (
        ("CRYOEM_POSE_DESIGN_FROZEN", frozen) if frozen else None,
        CryoEMPoseDesign.model_validate(held))
