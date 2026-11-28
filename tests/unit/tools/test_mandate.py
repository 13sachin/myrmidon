"""protocol_write and mandate_write on a planted system: what each writes, what each refuses,
what an approval binds, and what a protocol written again within it leaves standing. No
engine is called: the system's manifest is planted beside it."""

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

from myrmidon.analysis.selection import SelectionFinding, protocol_manifest, protocol_selection
from myrmidon.core import mandate as mandates
from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import REGISTRY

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


def _call(study, **params) -> dict:
    ctx, system = study
    return {"question": "Equilibrate the complex and run 1 ns of production at 300 K",
            "ceiling_core_h": 500.0,
            "system_files": [{"path": system["structure"], "kind": "structure"},
                             {"path": system["topology"], "kind": "topology"}],
            "stages": STAGES, "decisions_yours": LOCKS, **params}


def _write(study, **params):
    return write_study(study[0], _call(study, **params))


def _protocol(study, **params):
    """What protocol_write returns for the call, the mandate's fields left out."""
    call = _call(study, **params)
    return write_study(study[0], {k: v for k, v in call.items()
                                  if k not in ("question", "ceiling_core_h", "decisions_yours")})


def _held(study):
    return mandates.read_mandate(study[0].workspace)


def _spec(study):
    return read_protocol(study[0].workspace)


def test_mandate_pins_inline_qm_atoms_for_later_stage_selection(study):
    from myrmidon.core.manifest import SelectionDefinition

    spec = SelectionDefinition(of="ligand", atoms="heavy")
    params = {**QMMM_WRITE, "stages": [{**QMMM_WRITE["stages"][0], "qm_region": {
        "components": [spec.model_dump(mode="json")], "charge": 0, "padding_nm": 0.4}}]}
    obs = _write(study, decisions_yours=[], **params)
    assert obs.ok, obs.error
    found = protocol_selection(study[0], _spec(study), spec)
    assert found.definition == spec

# (what the call adds to an honest mandate, the code it is refused with, the findings that
# say why). A mandate whose stages, references and locks do not bind together is never put
# to the researcher; nor is a compiled engine file, which is the harness's, never the model's.
UNWRITTEN = [
    ({"stages": [{**STAGES[0], "compiled": {"nsteps": 100}}, *STAGES[1:]]},
     "INVALID_PARAMS", []),
    ({"stages": [*STAGES[:3], {**STAGES[3], "restraints": ["water"]}]},
     "MANDATE_STAGE", ["MANDATE_STAGE"]),  # no water in this system
    ({"decisions_yours": [{"said": "half a nanosecond",
                           "locks": {"production.duration_ps": 500}}]},
     "MANDATE_STAGE", ["MANDATE_STAGE"]),
    ({"decisions_yours": [{"said": "x", "locks": {"heat.duration_ps": 500}}]},
     "MANDATE_STAGE", ["MANDATE_STAGE"]),
    ({"decisions_yours": [{"said": "x", "locks": {"nvt.production_ns": 1}}]},
     "MANDATE_STAGE", ["MANDATE_STAGE"]),
    ({"stages": [*STAGES[:3], {**STAGES[3], "steps": 100}]}, "INVALID_PARAMS", []),
    ({"stages": [*STAGES[:3], {**STAGES[3], "fit_mode": "charges"}]}, "INVALID_PARAMS", []),
    # a stage runs on a parameter fit's topology or a system topology, not on another stage's
    ({"stages": [*STAGES[:3], {**STAGES[3], "parameters_from": "em"}]},
     "MANDATE_STAGE", ["MANDATE_STAGE"]),
    # a lock that contradicts its stage is refused, whether or not anything compiled reads it
    ({"decisions_yours": [{"said": "the em as dynamics",
                           "locks": {"em.kind": "molecular_dynamics"}}]},
     "MANDATE_STAGE", ["MANDATE_STAGE"]),
    # residues the selection's component does not have, by either numbering, select nothing
    ({"selections": {"site": {"of": "protein", "residues": ["500-510"]}},
      "deliverables": [{"name": "RMSD", "property": "rmsd", "target": "site",
                        "over": "production"}]}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    ({"selections": {"site": {"of": "protein", "residues": ["A:ALA167"],
                              "numbering": "deposit"}}}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    ({"stages": [{**s, "restraints": []} for s in STAGES], "decisions_yours": [],
      "deliverables": [{"name": "RMSD", "property": "rmsd", "target": "Protein_chain_B#1",
                        "over": "production"}]}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    ({"deliverables": [{"name": "pocket RMSD", "property": "rmsd", "target": "pocket",
                        "over": "production"}]}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    ({"deliverables": [{"name": "RMSD", "property": "rmsd", "target": "ligand",
                        "over": "prod"}]}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    # a ramp needs a thermostat to carry it (GROMACS has none), and an earlier stage to ramp
    # from
    ({"stages": [STAGES[0], {**STAGES[1], "temperature_k": {"to_k": 300}}, *STAGES[2:]],
      "decisions_yours": []}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    ({**QMMM_WRITE, "decisions_yours": [], "stages": [
        {**QMMM_WRITE["stages"][0], "temperature_k": {"to_k": 300}},
        {**QMMM_WRITE["stages"][0], "name": "cool"}]}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    # a stage starts from an earlier stage, or itself to extend its run
    ({**QMMM_WRITE, "decisions_yours": [], "stages": [
        {**QMMM_WRITE["stages"][0], "starts_from": "cool"},
        {**QMMM_WRITE["stages"][0], "name": "cool"}]}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    ({"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                      "coupling": {"scheme": "mimic"}},
      "stages": [{"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NPT",
                  "temperature_k": 300, "pressure_bar": 1, "steps": 100,
                  "qm_region": {"components": ["ligand"], "charge": 0}}],
      "decisions_yours": []}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    # residues are words, a number or a range
    ({"selections": {"site": {"of": "protein", "residues": [[1, "x"]]}}}, "INVALID_PARAMS", []),
]


@pytest.mark.parametrize("change,code,said", UNWRITTEN)
def test_a_study_that_cannot_bind_is_refused_and_no_mandate_written(study, change, code, said):
    obs = _write(study, **change)
    assert (obs.ok, obs.error.code, [f.id for f in obs.findings], _held(study)) == (
        False, code, said, None)

# (what else the call says, a lock, what is kept of it): a lock that binds no compiled key is
# dropped, its words kept: on a field of the mandate outside the stages, on one nothing
# compiled reads, on a mapping's item
DROPPED = [
    ({}, {"ceiling_core_h": 500}, {}),
    ({}, {"em.kind": "energy_minimization"}, {}),
    (QMMM_WRITE, {"hot.qm_region.padding_nm": 0.4}, {}),
    (QMMM_WRITE, {"*.qm_region": {"components": ["ligand"], "charge": 0}},
     {"*.qm_region": {"charge": 0}}),
]



@pytest.mark.parametrize("over,locks,kept", DROPPED)
def test_a_lock_that_binds_nothing_compiled_is_dropped_and_said(study, over, locks, kept):
    written = _write(study, **over, decisions_yours=[{"said": "as stated", "locks": locks}])
    assert (_held(study).locks[0].locks,
            "MANDATE_NOTE" in [f.id for f in written.findings]) == (kept, True)


def test_the_estimate_names_the_stages_it_cannot_price(study):
    """A coupled stage with no length."""
    written = _write(study, stages=[*STAGES, {
        "name": "qmmm", "kind": "energy_minimization", "regime": "qmmm",
        "qm_region": {"components": ["ligand"], "charge": 0}}])
    assert (written.unpriced, written.estimate_core_h > 0) == (["qmmm"], True)


def test_every_reference_is_pinned_with_the_atoms_it_holds(study):
    written = _protocol(study)
    held = _spec(study)
    assert (held.system.manifest.digest, {k: p.atoms for k, p in held.system.resolved.items()},
            bool(written.facts)) == (written.manifest["digest"], {"protein": 2, "ligand": 2},
                                     True)


def test_the_protocol_records_its_pinned_files_as_produced_artifacts(study):
    written = _protocol(study)
    held = _spec(study)
    outputs = {a.path: a.sha256 for a in written.artifacts}
    assert {p.path: outputs.get(p.path) for p in held.system.pins()} == {
        p.path: p.sha256 for p in held.system.pins()}


def test_a_restraint_named_by_its_target_alone_holds_its_heavy_atoms(study):
    _write(study)
    assert [r.atoms for r in _spec(study).stages[1].restraints] == ["heavy", "heavy"]


def test_the_force_field_left_unstated_is_read_from_the_topology(study):
    _write(study, hamiltonian=None)
    assert _spec(study).hamiltonian.mm == "amber"


def test_the_systems_manifest_is_said_with_what_each_restraint_switch_holds(study):
    shown = _protocol(study).manifest
    assert ([c["id"] for c in shown["components"]], shown["groups"]["ligand"],
            shown["coverage"]["gromacs:define:POSRES_LIG"]["atoms"],
            shown["correspondence"]["structure"]) == (
        ["Protein_chain_A#1", "JZ4#1"], ["JZ4#1"], {"JZ4": 2}, "verified")


@pytest.mark.parametrize("residues", [["1"], ["1-163"]])
def test_a_selections_residues_are_resolved_as_the_structure_numbers_them(study, residues):
    _write(study, selections={"site": {"of": "protein", "residues": residues}})
    assert _spec(study).system.resolved["site"].atoms == 2


@pytest.fixture
def approved(study):
    """The protocol and mandate written, and the mandate approved by the researcher."""
    _write(study)
    ws = study[0].workspace
    mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                             via="terminal")
    return study


# (what the protocol is written again with, the code it is refused with): within the
# researcher's locks and the pinned system the approval stands; what breaks either is theirs
REWRITTEN = [
    ({"stages": [STAGES[0], {**STAGES[1], "duration_ps": 200}, *STAGES[2:]]}, None),
    ({"observables": {"pose": {"property": "rmsd", "target": "ligand",
                               "over": "production"}}}, None),
    ({"stages": [*STAGES[:3], {**STAGES[3], "duration_ps": 500}]}, "MANDATE_DECISION"),
    ({"stages": [STAGES[0], {**STAGES[1], "temperature_k": 310}, *STAGES[2:]]},
     "MANDATE_DECISION"),
]


@pytest.mark.parametrize("change,code", REWRITTEN)
def test_a_protocol_written_again_within_the_approval_leaves_it_standing(approved, change,
                                                                        code):
    ws = approved[0].workspace
    before = (ws.root / "protocol.yaml").read_bytes()
    written = REGISTRY.call("protocol_write", approved[0], change)
    held = mandates.holding(ws)
    assert ((written.error.code if written.error else None), held is not None,
            (ws.root / "protocol.yaml").read_bytes() == before) == (code, True, code is not None)


def test_a_protocol_over_another_system_is_refused_under_an_approval(approved):
    ctx, system = approved
    ws = ctx.workspace
    other = ws.stage("input") / "other.gro"
    other.write_text(ws.resolve(system["structure"]).read_text().replace("3", "4", 1))
    written = REGISTRY.call("protocol_write", ctx, {"system_files": [
        {"path": ws.relpath(other), "kind": "structure"},
        {"path": system["topology"], "kind": "topology"}]})
    assert (written.error.code if written.error else None) == "MANDATE_SYSTEM", written.log_tail


def test_the_discovery_cache_beside_the_topology_is_not_what_an_approval_binds(approved):
    ctx, system = approved
    ws = ctx.workspace
    ws.resolve(system["topology"] + ".system.json").write_text("{}")
    assert (mandates.holding(ws) is not None, mandates.pinned_changes(ws, _held(approved))) == (
        True, [])


def test_an_edited_pinned_manifest_is_read_as_no_manifest(approved):
    ws = approved[0].workspace
    pinned = _spec(approved).system.manifest.path
    ws.resolve(pinned).write_text(ws.resolve(pinned).read_text() + " ")
    assert protocol_manifest(approved[0], _spec(approved)) is None


@pytest.mark.parametrize("edit", ["changed", "deleted"])
def test_a_pinned_selection_changed_or_gone_resolves_to_no_atoms(approved, edit):
    ws = approved[0].workspace
    pinned = ws.resolve(_spec(approved).system.resolved["ligand"].path)
    pinned.write_text(pinned.read_text() + " ")
    pinned.unlink(missing_ok=edit != "deleted")
    assert isinstance(protocol_selection(approved[0], _spec(approved), "ligand"),
                      SelectionFinding)

@pytest.fixture
def included(ws_ctx, engine):
    """The complex with its ligand's molecule in a file of its own the topology includes."""
    ctx = replace(ws_ctx, process=engine)
    stage = ctx.workspace.stage("input")
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    head, ligand = COMPLEX_TOP.split("[ moleculetype ]\nJZ4")
    ligand, rest = ligand.split("[ system ]")
    (stage / "jz4.itp").write_text("[ moleculetype ]\nJZ4" + ligand)
    files = planted_system(ctx, complex_manifest(),
                           head + '#include "jz4.itp"\n\n[ system ]' + rest, COMPLEX_GRO)
    return ctx, files


def test_editing_a_file_the_topology_includes_lapses_the_approval(included):
    ws = included[0].workspace
    _write(included)
    mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                             via="terminal")
    (ws.root / "01_input" / "jz4.itp").write_text(
        (ws.root / "01_input" / "jz4.itp").read_text() + "\n")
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
    _write((replace(ws_ctx, process=engine), adopted))
    assert {f.kind: f.source for f in _spec((ws_ctx, adopted)).system.files
            if f.kind != "itp"} == adopted


@pytest.fixture
def box(ws_ctx, engine):
    """A study of one structure file, its quick engine calls answered by nothing."""
    ctx = replace(ws_ctx, process=engine)
    (ctx.workspace.stage("input") / "conf.gro").write_text("acetone in water\n")
    return ctx


def _box(ctx, **params):
    """A mandate over the box, written through the tool."""
    return write_study(ctx, {
        "question": "Equilibrate the box", "ceiling_core_h": 10.0,
        "system_files": [{"path": "01_input/conf.gro", "kind": "structure"}], **params})


def _sign(ctx):
    ws = ctx.workspace
    return mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                                    via="terminal")


def test_a_mandate_with_no_ceiling_asks_for_one(box):
    unpriced = _box(box, ceiling_core_h=None, questions=["a?", "b?", "c?"])
    assert unpriced.status == "needs_input"


def test_a_written_mandate_holds_nothing_until_the_researcher_approves_it(box):
    _box(box)
    assert mandates.holding(box.workspace) is None


def test_an_approved_mandate_holds_for_the_digest_approved(box):
    written = _box(box)
    _sign(box)
    assert mandates.holding(box.workspace).digest == written.digest


def test_a_system_file_changed_since_approval_lapses_it_until_restored(box):
    written = _box(box)
    _sign(box)
    system = box.workspace.root / "01_input" / "conf.gro"
    system.write_text("another system\n")
    lapsed = mandates.holding(box.workspace)
    system.write_text("acetone in water\n")
    assert (lapsed, mandates.holding(box.workspace).digest) == (None, written.digest)



def test_an_approved_mandate_is_changed_only_by_a_revision(box):
    _box(box)
    _sign(box)
    refused = _box(box, ceiling_core_h=20.0)
    assert (refused.ok, mandates.read_mandate(box.workspace).ceiling_core_h) == (False, 10.0)


def test_a_revision_through_the_server_keeps_what_it_does_not_state_and_awaits_approval(box):
    import asyncio
    import json

    from myrmidon.server.mcp_server import build_server

    _box(box)
    _sign(box)
    pins = mandates.read_mandate(box.workspace).system_pins
    revised = json.loads(asyncio.run(build_server(ctx=box).call_tool("mandate_write", {
        "ceiling_core_h": 20.0, "revise": True, "reason": "a longer run"})).content[0].text)
    now = mandates.read_mandate(box.workspace)
    assert ((revised["ok"], revised["data"]["revision"], revised["data"]["approved"]),
            (now.question, now.system_pins), mandates.holding(box.workspace)) == (
        (True, 2, False), ("Equilibrate the box", pins), None)

# (what a revision states of the deadline, the revised mandate's deadline): a field left out
# is the revised mandate's; one stated as null is no deadline
@pytest.mark.parametrize("stated,deadline", [({}, 4.0), ({"deadline_h": None}, None),
                                             ({"deadline_h": 8.0}, 8.0)])
def test_a_revision_keeps_what_it_leaves_out_and_drops_what_it_states_as_null(box, stated,
                                                                              deadline):
    _box(box, deadline_h=4.0)
    _sign(box)
    revised = _box(box, revise=True, reason="another deadline", **stated)
    assert (revised.ok, mandates.read_mandate(box.workspace).recovery.deadline_h) == (
        True, deadline)


# (what a protocol written again states of the Hamiltonian, its MM method then): a field
# left out stays as the protocol holds it; one stated as null is read anew ("" from the
# topology)
@pytest.mark.parametrize("stated,mm", [({}, "amber"), ({"hamiltonian": None}, "")])
def test_a_protocol_keeps_what_a_call_leaves_out_and_reads_anew_what_it_states_as_null(
        box, stated, mm):
    from myrmidon.core.tool import REGISTRY

    assert _box(box, hamiltonian={"mm": "amber"}).ok
    written = REGISTRY.call("protocol_write", box, stated)
    assert (written.ok, read_protocol(box.workspace).hamiltonian.mm) == (True, mm)


def test_a_revision_keeps_every_mandate_before_it(box):
    _box(box)
    _sign(box)
    _box(box, ceiling_core_h=20.0, revise=True, reason="a longer run")
    assert len(list((box.workspace.state_dir / mandates.ARCHIVE_DIR).iterdir())) >= 2


# (the decision's target and keys, whether the mandate is written). A lock on a key its
# target reads is written; one nothing reads — on a tool, a set, or anywhere — would hold
# nothing the researcher approved
READ = [
    ("gromacs.production", {"nsteps": 500000, "dt": 0.002}),
    ("gromacs.nvt", {"define": "-DPOSRES -DPOSRES_LIG"}),
    ("*", {"ref_t": 300}),
    ("*", {"&SYSTEM/CHARGE": 0}),
    ("*", {}),  # a choice the system files or the ceiling hold: words, no keys
    ("gromacs.molecular_dynamics", {"nsteps": 500000}),  # a stage template, as a purpose set
    # every section the CPMD catalog indexes, and one it has not read: CPMD validates that
    ("*", {"&VDW/EMPIRICAL CORRECTION": "VDW PARAMETERS\nALL DFT-D2"}),
    ("*", {"&PROP/CHARGES": True, "&TDDFT/STATES": "SINGLET\n2"}),
    ("*", {"&LINRES/CONVERGENCE": "1.0E-5", "&RESP/POLAK": True}),
    ("*", {"&PIMD/TROTTER DIMENSION": 8, "&EXTE/ANY KEYWORD": 1}),
    ("*", {"pull-coord2-k": 1000}),  # an indexed mdp key of the catalogued family
    ("*", {"rot-k1": 500, "density-guided-simulation-group": "Protein"}),
    # a finding a decision accepts, its keys the evidence it is bound to
    ("QM_PP_XC_MISMATCH", {"functional": "GGA_XC_PBE", "C_MT_BLYP": "a" * 64}),
]
UNREAD = [
    ("script_run", {"max_segments": 5}),
    ("*", {"production_ns": 1}),
    ("*", {"SYSTEM/CHARGE": 0}),  # the gate reads a CPMD keyword by its & spelling
    ("gromacs.interactions", {"nsteps": 1}),  # only extended: no render cites it
    ("gromacs.genion", {"nstxout": 0}),  # genion's own run input, no job's
    ("forcefield.amber", {"rcoulomb": 1.0}),  # read through its purpose set
    ("box_qmmm_solute", {"distance_nm": 1.2}),  # renders no file
    ("*", {"&CPMD/TIMESTEPS IONS": 4}),  # a parsed section's parser reads no such keyword
]


@pytest.mark.parametrize("target,keys", READ)
def test_a_lock_on_keys_its_target_reads_is_written(box, target, keys):
    assert _box(box, decisions_yours=[{"said": "x", "target": target, "keys": keys}]).ok


@pytest.mark.parametrize("target,keys", UNREAD)
def test_a_lock_nothing_reads_is_refused(box, target, keys):
    obs = _box(box, decisions_yours=[{"said": "x", "target": target, "keys": keys}])
    assert (obs.ok, obs.error.code) == (False, "MANDATE_TARGET_UNREAD")


#: one classical stage a decision can name
NVT = [{"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
        "duration_ps": 100}]


# (the GROMACS version this machine runs; whether a lock on an mdp key the 2021.6 catalog
# lacks is written): grompp of another version is the one to read it
@pytest.mark.parametrize("version, written", [("2021.6", False), ("2023.3", True)])
def test_a_lock_on_an_mdp_key_of_another_version_is_left_to_grompp(box, version, written):
    from myrmidon.engines.discovery import EngineInfo

    ctx = replace(box, engines={**box.engines, "gromacs": EngineInfo(
        name="gromacs", path="gmx", version=version, available=True)})
    assert _box(ctx, decisions_yours=[{"said": "x", "target": "*",
                                       "keys": {"qmmm-cp2k-active": "true"}}]).ok is written


def test_a_lock_on_a_key_its_stage_renders_is_written(box):
    assert _box(box, hamiltonian={"mm": "amber"}, stages=NVT, decisions_yours=[
        {"said": "1 fs steps", "target": "nvt", "keys": {"dt": 0.001}}]).ok


def test_a_settlement_on_a_key_no_render_reads_is_refused(box):
    obs = _box(box, hamiltonian={"mm": "amber"}, stages=NVT, decisions_yours=[
        {"said": "x", "target": "nvt", "keys": {"&CPMD/TIMESTEP": 4}}])
    assert (obs.ok, obs.error.code) == (False, "MANDATE_TARGET_UNREAD")


def test_a_deliverables_parameter_its_tool_does_not_take_is_refused(box):
    refused = _box(box, deliverables=[{"name": "ligand RMSD", "tool": "observable_measure",
                                       "params": {"property": "rmsd", "fit": "x"}}])
    assert refused.ok is False


@pytest.fixture
def two_rmsds(box):
    """An approved mandate measuring RMSD two ways, and a count with no parameters."""
    _box(box, deliverables=[
        {"name": "ligand RMSD", "tool": "observable_measure",
         "params": {"property": "rmsd", "selection": "backbone"}},
        {"name": "backbone RMSD", "tool": "observable_measure",
         "params": {"property": "rmsd", "selection": "name CA"}},
        {"name": "the count"}])
    _sign(box)
    return box.workspace


def test_an_observable_written_without_parameters_states_none(two_rmsds):
    import yaml

    written = yaml.safe_load((two_rmsds.root / "protocol.yaml").read_text())
    assert "params" not in written["observables"]["the count"]


# a call that matches a deliverable wholly, or shares no first parameter with any, is told
# nothing
@pytest.mark.parametrize("params", [{"property": "rmsd", "selection": "backbone"},
                                    {"property": "rmsd", "selection": "name CA"},
                                    {"property": "min_distance"}])
def test_a_measurement_as_a_deliverable_states_it_is_told_nothing(two_rmsds, params):
    assert mandates.deliverable_findings(two_rmsds, "observable_measure", params) == []


def test_a_measurement_otherwise_than_the_deliverables_sharing_its_first_parameter_is_said(
        two_rmsds):
    said = mandates.deliverable_findings(two_rmsds, "observable_measure",
                                         {"property": "rmsd", "selection": "protein"})
    assert [f.id for f in said] == ["DELIVERABLE_MEASURED_OTHERWISE"] * 2


def test_a_selection_that_leaves_the_spin_open_waits_on_the_researcher(ws_ctx, engine):
    """A multiplicity the selected electrons do not decide is not the default's: the mandate
    waits until a stage states it."""
    import json

    from tests.conftest import GROMACS_FIXTURES, QM_HAMILTONIAN, REGION, compiles, prepqm_answers

    stage = ws_ctx.workspace.stage("input")
    for name in ("acetone_equilibrated.top", "acetone.itp", "acetone_equilibrated.gro"):
        shutil.copy(ACETONE / name, stage / name)
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    top, gro = "01_input/acetone_equilibrated.top", "01_input/acetone_equilibrated.gro"
    prepqm_answers(engine, "act")
    compiles(engine, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    selected = REGISTRY.call("qm_region", ws_ctx, {
        "topology": top, "coords": gro, "selections": ["add resname is ACT"],
        "padding_nm": 0.4})
    assert selected.ok, selected.summary
    side = ws_ctx.workspace.resolve(next(a.path for a in selected.artifacts
                                        if a.role == "provenance"))
    # Decision input fixture, not an engine-derived chemical conclusion.
    side.write_text(json.dumps({**json.loads(side.read_text()), "multiplicity": None,
                               "spin_why": "the supplied chemistry record leaves spin open"}))

    def written(region):
        return write_study(ws_ctx, {
            "question": "q", "ceiling_core_h": 5000.0, "hamiltonian": QM_HAMILTONIAN,
            "system_files": [{"path": gro, "kind": "structure"},
                             {"path": top, "kind": "topology"}],
            "selections": {"solute": {"of": "ligand"}},
            "stages": [{"name": "run", "kind": "molecular_dynamics", "regime": "qmmm",
                        "ensemble": "NVE", "steps": 5, "qm_region": region}]})

    assert (written(REGION).status, written({**REGION, "multiplicity": 1}).status) == (
        "needs_input", "ready")
    from myrmidon.core.lineage import latest_outputs
    from myrmidon.core.observation import model_view

    side = latest_outputs(ws_ctx.workspace, "qm_region").get("provenance")
    ws_ctx.workspace.resolve(side).write_text("{")
    obs = written({**REGION, "multiplicity": 1})
    unread = [f for f in model_view(obs)["findings"] if f["id"] == "READER_DATA_UNREAD"]
    assert unread[0]["details"]["file"] == side
    assert unread[0]["details"]["section"] == "region chemistry"
    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.mimic.preparation import prepare_findings

    spec = read_protocol(ws_ctx.workspace)
    findings = prepare_findings(ws_ctx, spec, spec.stages[0], gro)
    assert any(f.id == "READER_DATA_UNREAD" and f.details["file"] == side for f in findings)


def _qmmm(name, **over):
    from tests.conftest import REGION

    return {"name": name, "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
            "steps": 10,
            "qm_region": REGION, **over}


#: the recorded prepqm answer (tests/fixtures/mimicpy/) for each selection a test makes
RECORDED = {("add resname is ACT",): "act", ("add-bound resname is ACT",): "act_bound",
            ("add resname is ACT", "add resid is 2"): "act_and_water",
            ("add id >= 1 and id <= 10",): "ids"}


def _select_on(ctx, coords, selection="add resname is ACT", **over):
    from tests.conftest import prepqm_answers

    selections = over.get("selections") or [selection]
    prepqm_answers(ctx.process, RECORDED.get(tuple(selections), "ids"))
    selected = REGISTRY.call("qm_region", ctx, {
        "topology": "01_input/acetone_equilibrated.top", "coords": coords,
        "selections": [selection], "padding_nm": 0.4, **over})
    assert selected.ok, selected.summary
    return selected


def _study_before_selecting(ws_ctx, stages, **extra):
    """Acetone in water under an approved mandate that was written before any selection."""
    import shutil

    from tests.conftest import ACETONE, GROMACS_FIXTURES, QM_HAMILTONIAN, compiles

    from myrmidon.core import mandate as mandates

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    for name in ("acetone_equilibrated.top", "acetone.itp", "acetone_equilibrated.gro"):
        (stage / name).write_text((ACETONE / name).read_text())
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    return {"question": "q", "ceiling_core_h": 5000.0, "hamiltonian": QM_HAMILTONIAN,
            "system_files": [{"path": "01_input/acetone_equilibrated.gro", "kind": "structure"},
                             {"path": "01_input/acetone_equilibrated.top", "kind": "topology"}],
            "selections": {"solute": {"of": "ligand"}}, "stages": stages, **extra}, mandates


def test_a_lock_on_the_spin_does_not_settle_an_open_charge(ws_ctx):
    import json

    from tests.conftest import REGION

    call, _ = _study_before_selecting(ws_ctx, [_qmmm("first", qm_region={
        **REGION, "multiplicity": 1})])
    selected = _select_on(ws_ctx, "01_input/acetone_equilibrated.gro")
    side = ws_ctx.workspace.resolve(next(a.path for a in selected.artifacts
                                         if a.role == "provenance"))
    side.write_text(json.dumps({**json.loads(side.read_text()), "charge": None}))
    spin = {"said": "a singlet", "locks": {"first.qm_region.multiplicity": 1}}
    asked = write_study(ws_ctx, {**call, "decisions_yours": [spin]})
    assert asked.status != "ready"
    charge = {"said": "neutral", "locks": {"first.qm_region.charge": 0}}
    settled = write_study(ws_ctx, {**call, "decisions_yours": [charge]})
    assert settled.status == "ready", settled.summary


def test_a_parametrised_ligands_prepared_form_is_among_the_choices_the_approval_shows(included):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import PreparedForm
    from myrmidon.core.provenance import ProvenanceEvent

    ctx, _ = included
    ws = ctx.workspace
    ws.ledger.append(ProvenanceEvent(
        tool="ligand_parametrize", outputs=[ArtifactRef.from_path(
            ws.resolve("01_input/jz4.itp"), "itp", root=ws.root)],
        result=PreparedForm(molecule="JZ4", hydrogens=12, net_charge=0, mode="bonded file")))
    _write(included)
    shown = mandates.view(ws, mandates.read_mandate(ws))["choices"]
    assert [line.split(":")[0] for line in shown] == ["modeling, JZ4"]

def test_a_coupled_mandate_refuses_a_skewed_system_before_approval(ws_ctx):
    planted_complex(ws_ctx)
    structure = "\n".join([*COMPLEX_GRO.splitlines()[:-1], "3 3 3 0 0 0 0 1 1"]) + "\n"
    files = planted_system(ws_ctx, manifest=complex_manifest(), topology=COMPLEX_TOP,
                           structure=structure)
    obs = _write((ws_ctx, files), decisions_yours=[], **QMMM_WRITE)
    assert obs.error.code == "QMMM_BOX_NOT_RECTANGULAR", obs.summary


def test_an_unknown_qm_method_refuses_the_mandate_naming_the_known_ones(study):
    obs = _write(study, **{**QMMM_WRITE, "hamiltonian": {
        "qm": {"method": "absent"}, "coupling": {"scheme": "mimic"}}},
        decisions_yours=[])
    assert not obs.ok
    assert obs.error.code == "MANDATE_METHOD_UNKNOWN"
    assert "blyp_mt" in obs.error.message
    assert _held(study) is None


def test_an_element_the_method_lacks_refuses_the_mandate_naming_it(ws_ctx):
    planted_complex(ws_ctx)
    manifest = complex_manifest()
    for atom in manifest.templates[manifest.components[1].molecule]:
        atom.element = "Cl"
    system = planted_system(ws_ctx, manifest, topology=COMPLEX_TOP, structure=COMPLEX_GRO)
    obs = _write((ws_ctx, system), **QMMM_WRITE, decisions_yours=[])
    assert not obs.ok
    assert obs.error.code == "QM_PP_SPECIES_UNCHOSEN"
    assert "Cl" in obs.error.message
    assert mandates.read_mandate(ws_ctx.workspace) is None


def test_unknown_region_elements_allow_a_protocol_with_a_finding(study):
    obs = _protocol(study, **QMMM_WRITE)
    assert obs.ok, obs.summary
    assert "QM_METHOD_FIT_UNKNOWN" in {f.id for f in obs.findings}
    assert "unknown" in obs.method_context


def test_a_method_taken_from_a_protocol_is_shown_with_its_evidence(study):
    import yaml

    from myrmidon.knowledge.methods import Protocol, ProtocolStore

    ctx, system = study
    protocol = Protocol(id="local", title="Local protocol", applicability="A small region",
                        sources=[{"kind": "in_house", "text": "local check",
                                  "evidence": ["ev-check"]}], stages=QMMM_WRITE["stages"],
                        hamiltonian=QMMM_WRITE["hamiltonian"])
    folder = ctx.workspace.root / "protocols"
    folder.mkdir()
    (folder / "local.yaml").write_text(yaml.safe_dump(protocol.model_dump(mode="json")))
    ctx = replace(ctx, protocols=ProtocolStore(path=folder))
    study = ctx, system
    obs = _write(study, protocol="local", stages=[], decisions_yours=[])
    assert obs.ok, obs.summary
    evidence = "\n".join(_spec(study).hamiltonian.evidence)
    assert ("blyp_mt@v5" in evidence, "cutoff 70 Ry" in evidence) == (True, True)


def test_the_first_mandate_prices_the_selected_region_before_partitioning(study):
    obs = _write(study, **QMMM_WRITE, decisions_yours=[])
    assert obs.ok, obs.summary
    price = obs.stage_prices["hot"]
    assert price["core_h"] is not None and not price["measured"]


def test_a_compiled_seed_is_written_without_a_manifest_and_kept_on_revision(ws_ctx):
    from myrmidon.core.mandate import compute_digest, read_mandate, record_approval

    ws = ws_ctx.workspace
    (ws.root / "source.inp").write_text("opaque scientific bytes\n")
    (ws.root / "source.tpr").write_bytes(b"compiled bytes")
    params = {"question": "run supplied input", "ceiling_core_h": 2,
        "stages": [{"name": "supplied", "kind": "task", "regime": "qmmm", "seed": {
            "files": [
                {"source": "source.inp", "destination": "input.inp", "role": "cpmd_input"},
                {"source": "source.tpr", "destination": "run.tpr", "role": "tpr"}]}}]}
    obs = write_study(ws_ctx, params)
    assert obs.ok, obs.summary
    held, spec = read_mandate(ws), read_protocol(ws)
    seeded = spec.stages[0].seed.files
    assert (held.status, spec.system.manifest, spec.system.files,
            {file.role for file in seeded}, [p.path for p in held.system_pins]) == (
        "ready", None, [], {"cpmd_input", "tpr"}, [f.pin.path for f in seeded])
    record_approval(ws, held, approver="researcher", via="terminal")
    (ws.root / "source.inp").write_text("external source changed")
    assert compute_digest(ws, held) == held.digest
    revised = write_study(ws_ctx, {"revise": True, "reason": "new ceiling",
                                   "ceiling_core_h": 3})
    assert revised.ok, revised.summary
    assert read_protocol(ws).stages[0].seed.files == seeded


@pytest.mark.parametrize("source,pin,refusal", [
    ("absent", None, "seed file not found"),
    ("first", {"path": "first", "sha256": "0" * 64}, "supplied pin"),
])
def test_seed_source_resolution_refusals(ws_ctx, source, pin, refusal):
    from myrmidon.core.simulation import Stage
    from myrmidon.orchestration.mandate_compile import ProtocolStatement, _seed_sources

    (ws_ctx.workspace.root / "first").write_bytes(b"first bytes")
    params = ProtocolStatement(stages=[Stage.model_validate({
        "name": "first", "kind": "task", "seed": {"files": [{
            "source": source, "destination": "input", "role": "mdp", "pin": pin}]}})])
    with pytest.raises(ValueError, match=refusal):
        _seed_sources(ws_ctx, params, None)


def test_seed_source_resolution_preserves_access_refusal(ws_ctx, tmp_path):
    from myrmidon.core.access import SessionPolicy
    from myrmidon.core.simulation import Stage
    from myrmidon.core.tool import Refused
    from myrmidon.orchestration.mandate_compile import ProtocolStatement, _seed_sources

    source = tmp_path / "outside"
    source.write_bytes(b"not authorized")
    ws_ctx.policy = SessionPolicy(study=ws_ctx.workspace.root.resolve())
    params = ProtocolStatement(stages=[Stage.model_validate({
        "name": "first", "kind": "task", "seed": {"files": [{
            "source": str(source), "destination": "input", "role": "mdp"}]}})])
    with pytest.raises(Refused) as refused:
        _seed_sources(ws_ctx, params, None)
    assert {f.id for f in refused.value.findings} == {"ACCESS_OUTSIDE_SESSION"}


def test_seed_files_of_two_stages_remain_independent(ws_ctx):
    ws = ws_ctx.workspace
    stages = []
    for name in ("first", "second"):
        (ws.root / name).write_bytes(name.encode())
        stages.append({"name": name, "kind": "task", "regime": "mm",
            "seed": {"files": [{"source": name, "destination": "same.mdp", "role": "mdp"}]}})
    obs = write_study(ws_ctx, {"question": "supplied stages",
                               "ceiling_core_h": 2, "stages": stages})
    assert obs.ok, obs.summary
    pins = [stage.seed.files[0].pin for stage in read_protocol(ws).stages]
    assert [ws.resolve(pin.path).read_bytes() for pin in pins] == [b"first", b"second"]


@pytest.mark.parametrize("schema,code", [(1, "MANDATE_SCHEMA_UNSUPPORTED"),
                                         (2, "MANDATE_SCHEMA_FROZEN"),
                                         (3, "MANDATE_SCHEMA_FROZEN")])
def test_a_mandate_older_than_schema_4_is_never_written_over(box, schema, code):
    _box(box)
    held = box.workspace.root / mandates.MANDATE_FILE
    held.write_text(held.read_text().replace("schema: 4", f"schema: {schema}", 1))
    before = held.read_bytes()
    written = _box(box, ceiling_core_h=20.0, revise=True, reason="more")
    assert (written.ok, written.error.code, held.read_bytes()) == (False, code, before)


def test_a_schema_3_mandate_cannot_be_approved(box):
    """A schema 3 file written with its own digest is ready, and still not the researcher's to
    approve: nothing would book under it."""
    _box(box)
    ws = box.workspace
    old = mandates.write_mandate(ws, mandates.read_mandate(ws).model_copy(
        update={"schema_version": 3}))
    assert (old.status, bool(mandates.view(ws, old)["blocked"])) == ("ready", True)
