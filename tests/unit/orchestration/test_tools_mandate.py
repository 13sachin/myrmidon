"""mandate_write on a planted system: what it writes, what it refuses, and what an approval
binds. No engine is called: the system's manifest is planted beside it."""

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
)
from tests.conftest import COMPLEX_LOCKS as LOCKS
from tests.conftest import COMPLEX_STAGES as STAGES

from myrmidon.analysis.selection import SelectionFinding, mandate_selection
from myrmidon.core import mandate as mandates
from myrmidon.core.tool import REGISTRY

QMMM_WRITE = {"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                              "coupling": {"scheme": "mimic"}},
              "stages": [{"name": "hot", "kind": "dynamics", "regime": "qmmm",
                          "ensemble": "NVT", "temperature_k": 300, "steps": 100,
                          "qm_region": {"components": ["ligand"], "charge": 0,
                                        "padding_nm": 0.4}}]}


@pytest.fixture
def study(ws_ctx, engine):
    """A study holding the complex and its planted manifest; any engine call fails it."""
    ctx = replace(ws_ctx, process=engine)
    return ctx, planted_complex(ctx)


def _write(study, **params):
    ctx, system = study
    return REGISTRY.call("mandate_write", ctx, {
        "question": "Equilibrate the complex and run 1 ns of production at 300 K",
        "ceiling_core_h": 500.0,
        "system_files": [{"path": system["structure"], "kind": "structure"},
                         {"path": system["topology"], "kind": "topology"}],
        "stages": STAGES, "decisions_yours": LOCKS, **params})


def _held(study):
    return mandates.read_mandate(study[0].workspace)


def test_mandate_pins_inline_qm_atoms_for_later_stage_selection(study):
    from myrmidon.core.manifest import SelectionDefinition

    spec = SelectionDefinition(of="ligand", atoms="heavy")
    params = {**QMMM_WRITE, "stages": [{**QMMM_WRITE["stages"][0], "qm_region": {
        "components": [spec.model_dump(mode="json")], "charge": 0, "padding_nm": 0.4}}]}
    obs = _write(study, decisions_yours=[], **params)
    assert obs.ok, obs.error
    found = mandate_selection(study[0], _held(study), spec)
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
    ({"decisions_yours": [{"said": "the em as dynamics", "locks": {"em.kind": "dynamics"}}]},
     "MANDATE_STAGE", ["MANDATE_STAGE", "MANDATE_STAGE"]),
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
      "stages": [{"name": "hot", "kind": "dynamics", "regime": "qmmm", "ensemble": "NPT",
                  "temperature_k": 300, "pressure_bar": 1, "steps": 100,
                  "qm_region": {"components": ["ligand"], "charge": 0}}],
      "decisions_yours": []}, "MANDATE_STAGE", ["MANDATE_STAGE"]),
    # residues are words, a number or a range
    ({"selections": {"site": {"of": "protein", "residues": [[1, "x"]]}}}, "INVALID_PARAMS", []),
]


@pytest.mark.parametrize("change,code,said", UNWRITTEN)
def test_a_mandate_that_cannot_bind_is_refused_and_not_written(study, change, code, said):
    obs = _write(study, **change)
    assert (obs.ok, obs.error.code, [f.id for f in obs.findings], _held(study)) == (
        False, code, said, None)


def test_a_written_mandate_is_priced_on_this_machine_with_nothing_to_say(study):
    written = _write(study)
    assert (_held(study).cost.estimate_core_h > 0, written.findings) == (True, [])


# (what else the call says, a lock, what is kept of it): a lock that binds no compiled key is
# dropped, its words kept: on a field of the mandate outside the stages, on one nothing
# compiled reads, on a mapping's item
DROPPED = [
    ({}, {"ceiling_core_h": 500}, {}),
    ({}, {"em.kind": "minimize"}, {}),
    (QMMM_WRITE, {"hot.qm_region.padding_nm": 0.4}, {}),
    (QMMM_WRITE, {"*.qm_region": {"components": ["ligand"], "charge": 0}},
     {"*.qm_region": {"charge": 0}}),
]


@pytest.mark.parametrize("over,locks,kept", DROPPED)
def test_a_lock_that_binds_nothing_compiled_is_dropped_and_said(study, over, locks, kept):
    written = _write(study, **over, decisions_yours=[{"said": "as stated", "locks": locks}])
    assert (_held(study).decisions.yours[0].locks,
            "MANDATE_NOTE" in [f.id for f in written.findings]) == (kept, True)


def test_a_topology_a_stage_runs_on_is_held_at_its_system_files_path(study):
    _write(study, stages=[*STAGES[:3], {**STAGES[3], "parameters_from": "01_input/./topol.top"}])
    assert _held(study).method.stages[3].parameters_from == "01_input/topol.top"


def test_the_estimate_names_the_stages_it_cannot_price(study):
    """A coupled stage with no length."""
    _write(study, stages=[*STAGES, {"name": "qmmm", "kind": "minimize", "regime": "qmmm",
                                    "qm_region": {"components": ["ligand"], "charge": 0}}])
    assert (_held(study).cost.unpriced, _held(study).cost.estimate_core_h > 0) == (["qmmm"], True)


def test_every_reference_is_pinned_with_the_atoms_it_holds(study):
    written = _write(study)
    held = _held(study)
    assert (held.system.manifest.digest, {k: p.atoms for k, p in held.system.resolved.items()},
            bool(written.facts)) == (written.manifest["digest"], {"protein": 2, "ligand": 2},
                                     True)


def test_mandate_records_its_pinned_files_as_produced_artifacts(study):
    written = _write(study)
    held = _held(study)
    outputs = {a.path: a.sha256 for a in written.artifacts}
    assert {p.path: outputs.get(p.path) for p in held.system.pins()} == {
        p.path: p.sha256 for p in held.system.pins()}


def test_a_restraint_named_by_its_target_alone_holds_its_heavy_atoms(study):
    _write(study)
    assert [r.atoms for r in _held(study).method.stages[1].restraints] == ["heavy", "heavy"]


def test_the_force_field_left_unstated_is_read_from_the_topology(study):
    _write(study, hamiltonian=None)
    assert _held(study).system.hamiltonian.mm == "amber"


def test_the_systems_manifest_is_said_with_what_each_restraint_switch_holds(study):
    shown = _write(study).manifest
    assert ([c["id"] for c in shown["components"]], shown["groups"]["ligand"],
            shown["coverage"]["gromacs:define:POSRES_LIG"]["atoms"],
            shown["correspondence"]["structure"]) == (
        ["Protein_chain_A#1", "JZ4#1"], ["JZ4#1"], {"JZ4": 2}, "verified")


@pytest.mark.parametrize("residues", [["1"], ["1-163"]])
def test_a_selections_residues_are_resolved_as_the_structure_numbers_them(study, residues):
    _write(study, selections={"site": {"of": "protein", "residues": residues}})
    assert _held(study).system.resolved["site"].atoms == 2


@pytest.fixture
def approved(study):
    """The mandate written and approved by the researcher."""
    _write(study)
    ws = study[0].workspace
    mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                             via="terminal")
    return study


def test_the_discovery_cache_beside_the_topology_is_not_what_an_approval_binds(approved):
    ctx, system = approved
    ws = ctx.workspace
    ws.resolve(system["topology"] + ".system.json").write_text("{}")
    assert (mandates.holding(ws) is not None, mandates.pinned_changes(ws, _held(approved))) == (
        True, [])


def test_an_edited_pinned_manifest_lapses_the_approval(approved):
    ws = approved[0].workspace
    pinned = _held(approved).system.manifest.path
    ws.resolve(pinned).write_text(ws.resolve(pinned).read_text() + " ")
    assert (mandates.holding(ws), mandates.pinned_changes(ws, _held(approved))) == (None,
                                                                                   [pinned])


@pytest.mark.parametrize("edit", ["changed", "deleted"])
def test_a_pinned_selection_changed_or_gone_lapses_the_approval(approved, edit):
    ws = approved[0].workspace
    pinned = ws.resolve(_held(approved).system.resolved["ligand"].path)
    pinned.write_text(pinned.read_text() + " ")
    pinned.unlink(missing_ok=edit != "deleted")
    assert (mandates.holding(ws), mandates.pinned_changes(ws, _held(approved)),
            isinstance(mandate_selection(approved[0], _held(approved), "ligand"),
                       SelectionFinding)) == (None, [ws.relpath(pinned)], True)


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


def test_a_file_the_topology_includes_is_one_of_the_systems_files(included):
    _write(included)
    assert {f.path: f.kind for f in _held(included).system.files}["01_input/jz4.itp"] == "itp"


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
    assert {f.kind: f.source for f in _held((ws_ctx, adopted)).system.files
            if f.kind != "itp"} == adopted


@pytest.fixture
def box(ws_ctx, engine):
    """A study of one structure file, its quick engine calls answered by nothing."""
    ctx = replace(ws_ctx, process=engine)
    (ctx.workspace.stage("input") / "conf.gro").write_text("acetone in water\n")
    return ctx


def _box(ctx, **params):
    """A mandate over the box, written through the tool."""
    return REGISTRY.call("mandate_write", ctx, {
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
    assert (refused.ok, mandates.read_mandate(box.workspace).cost.ceiling_core_h) == (False, 10.0)


def test_a_revision_through_the_server_keeps_what_it_does_not_state_and_awaits_approval(box):
    import asyncio
    import json

    from myrmidon.server.mcp_server import build_server

    _box(box)
    _sign(box)
    files = mandates.read_mandate(box.workspace).system.files
    revised = json.loads(asyncio.run(build_server(ctx=box).call_tool("mandate_write", {
        "ceiling_core_h": 20.0, "revise": True, "reason": "a longer run"})).content[0].text)
    now = mandates.read_mandate(box.workspace)
    assert ((revised["ok"], revised["data"]["revision"], revised["data"]["approved"]),
            (now.question, now.system.files), mandates.holding(box.workspace)) == (
        (True, 2, False), ("Equilibrate the box", files), None)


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
    ("gromacs.dynamics", {"nsteps": 500000}),  # a stage template, as a purpose set
    # every section the CPMD catalog indexes, and one it has not read: CPMD validates that
    ("*", {"&VDW/EMPIRICAL CORRECTION": "VDW PARAMETERS\nALL DFT-D2"}),
    ("*", {"&PROP/CHARGES": True, "&TDDFT/STATES": "SINGLET\n2"}),
    ("*", {"&LINRES/CONVERGENCE": "1.0E-5", "&RESP/POLAK": True}),
    ("*", {"&PIMD/TROTTER DIMENSION": 8, "&EXTE/ANY KEYWORD": 1}),
    ("*", {"pull-coord2-k": 1000}),  # an indexed mdp key of the catalogued family
    ("*", {"rot-k1": 500, "density-guided-simulation-group": "Protein"}),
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
def test_a_decision_on_keys_its_target_reads_is_written(box, target, keys):
    assert _box(box, decisions_yours=[{"said": "x", "target": target, "keys": keys}]).ok


@pytest.mark.parametrize("target,keys", UNREAD)
def test_a_decision_nothing_reads_is_refused(box, target, keys):
    obs = _box(box, decisions_yours=[{"said": "x", "target": target, "keys": keys}])
    assert (obs.ok, obs.error.code) == (False, "MANDATE_TARGET_UNREAD")


#: one classical stage a decision can name
NVT = [{"name": "nvt", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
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


def test_a_decision_on_a_key_its_stage_renders_is_written(box):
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


def test_a_deliverable_written_without_parameters_keeps_its_digest(two_rmsds):
    assert "params" not in mandates.read_mandate(two_rmsds).body()["deliverables"][2]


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
        return REGISTRY.call("mandate_write", ws_ctx, {
            "question": "q", "ceiling_core_h": 5000.0, "hamiltonian": QM_HAMILTONIAN,
            "system_files": [{"path": gro, "kind": "structure"},
                             {"path": top, "kind": "topology"}],
            "selections": {"solute": {"of": "ligand"}},
            "stages": [{"name": "run", "kind": "dynamics", "regime": "qmmm",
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
    from myrmidon.core.mandate import read_mandate
    from myrmidon.engines.mimic.preparation import prepare_findings

    mandate = read_mandate(ws_ctx.workspace)
    findings = prepare_findings(ws_ctx, mandate, mandate.method.stages[0], gro)
    assert any(f.id == "READER_DATA_UNREAD" and f.details["file"] == side for f in findings)



def _qmmm(name, **over):
    from tests.conftest import REGION

    return {"name": name, "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE", "steps": 10,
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
    asked = REGISTRY.call("mandate_write", ws_ctx, {**call, "decisions_yours": [spin]})
    assert asked.status != "ready"
    charge = {"said": "neutral", "locks": {"first.qm_region.charge": 0}}
    settled = REGISTRY.call("mandate_write", ws_ctx, {**call, "decisions_yours": [charge]})
    assert settled.status == "ready", settled.summary



def _parametrised(ctx, path="01_input/jz4.itp", **form) -> str:
    """The ledger event of a parametrisation that wrote the molecule file ``path`` and
    states the form it prepared."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import PreparedForm
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ctx.workspace
    return ws.ledger.append(ProvenanceEvent(
        tool="ligand_parametrize", outputs=[ArtifactRef.from_path(ws.resolve(path), "itp",
                                                                  root=ws.root)],
        result=PreparedForm(**{"molecule": "JZ4", "hydrogens": 12, "net_charge": 0,
                               "mode": "add_by_valence", **form})))


def _derived(study) -> list:
    return [p for p in _held(study).decisions.proposed if p.event]


def test_a_parametrised_ligand_yields_one_derived_choice(included):
    made = _parametrised(included[0])
    _write(included)
    assert [p.event for p in _derived(included)] == [made]


def test_writing_the_mandate_again_keeps_one_choice(included):
    _parametrised(included[0])
    _write(included)
    _write(included, revise=True)
    assert len(_derived(included)) == 1


def test_a_model_proposal_cannot_replace_the_derived_form(included):
    made = _parametrised(included[0])
    _write(included, decisions_proposed=[{
        "what": "JZ4 as the dictionary's +1 form", "event": made,
        "target": "ligand_parametrize", "keys": {"net_charge": 1}}])
    assert [p.keys["net_charge"] for p in _derived(included)] == [0]


def test_a_charge_the_researcher_locked_is_shown_as_theirs(included):
    _parametrised(included[0])
    _write(included, decisions_yours=[*LOCKS, {"said": "JZ4 is neutral here",
                                               "target": "ligand_parametrize",
                                               "keys": {"net_charge": 0}}])
    assert _derived(included) == []


def test_a_molecule_no_call_wrote_has_no_derived_choice(included):
    _write(included)
    assert _derived(included) == []


@pytest.mark.parametrize("link", ["event", "reference"])
def test_a_linked_comment_is_part_of_one_prepared_choice(included, link):
    made = _parametrised(included[0], molecule="LIG")
    links = {"event": {"event": made}, "reference": {"references": [
        {"kind": "event", "ref": made, "claim": "the preparation"}]}}
    _write(included, decisions_proposed=[{"what": "a comment on this form", **links[link]}])
    assert [(p.event, p.comments) for p in _derived(included)] == [
        (made, ["a comment on this form"])]


def test_a_rewritten_choice_keeps_one_copy_of_its_comment(included):
    made = _parametrised(included[0], molecule="LIG")
    _write(included, decisions_proposed=[{"what": "a comment on this form", "event": made}])
    _write(included, revise=True)
    assert [(p.event, p.comments) for p in _derived(included)] == [
        (made, ["a comment on this form"])]


def test_a_locked_charge_retains_the_recorded_preparation(included):
    made = _parametrised(included[0], molecule="LIG", basis={"says": "the supplied form",
        "references": [{"kind": "source", "ref": "a supplied record", "claim": "identity"}]})
    _write(included, decisions_yours=[*LOCKS, {"said": "use the neutral form",
        "target": "ligand_parametrize", "keys": {"net_charge": 0}}])
    held = _held(included).decisions.yours[-1].preparations
    assert [(p.event, p.keys, p.source, [r.ref for r in p.references]) for p in held] == [
        (made, {"net_charge": 0, "hydrogens": "add_by_valence"}, "the supplied form",
         ["a supplied record"])]


@pytest.mark.parametrize("kind,ref", [("file", "absent.txt"), ("event", "ev-absent")])
def test_a_comment_cannot_add_an_unresolved_reference(included, kind, ref):
    made = _parametrised(included[0], molecule="LIG")
    result = _write(included, decisions_proposed=[{"what": "a comment", "references": [
        {"kind": "event", "ref": made, "claim": "the preparation"},
        {"kind": kind, "ref": ref, "claim": "extra support"}]}])
    assert result.error.code == "BASIS_REFERENCE_UNRESOLVED"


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
    assert obs.error.code == "QM_ELEMENT_NOT_COVERED"
    assert "Cl" in obs.error.message
    assert mandates.read_mandate(ws_ctx.workspace) is None


def test_unknown_region_elements_allow_a_mandate_with_a_finding(study):
    obs = _write(study, **QMMM_WRITE, decisions_yours=[])
    assert obs.ok, obs.summary
    assert "QM_METHOD_FIT_UNKNOWN" in {f.id for f in obs.findings}
    assert "unknown" in obs.method_context


def test_a_method_taken_from_the_protocol_is_recorded_as_a_proposal_with_references(study):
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
    proposals = _held(study).decisions.proposed
    for role in ("mm", "qm", "coupling"):
        matching = [p for p in proposals if p.target == f"hamiltonian.{role}"]
        assert len(matching) == 1
        assert any(r.kind == "knowledge" and r.ref.startswith("method:")
                   for r in matching[0].references)
    rendered = mandates.render(_held(study))
    assert "covers H,C,N,O" in rendered
    assert "cutoff 70 Ry" in rendered
    assert "tutorial" in rendered


def test_an_explicit_method_keeps_its_proposed_basis(study):
    proposal = {"what": "The selected functional", "target": "hamiltonian.qm",
                "source": "the researcher's comparison", "references": [
                    {"kind": "source", "ref": "doi:10.example/comparison",
                 "claim": "functional choice"}]}
    obs = _write(study, **QMMM_WRITE, decisions_yours=[], decisions_proposed=[proposal])
    assert obs.ok, obs.summary
    assert [p.model_dump(exclude_defaults=True) for p in _held(study).decisions.proposed
            if p.target == "hamiltonian.qm"] == [proposal]


def test_protocol_preview_pushes_method_evidence_without_a_system(ws_ctx):
    obs = REGISTRY.call("protocol_preview", ws_ctx, {"protocol": "mimic_qmmm_solvated_solute"})
    assert obs.ok, obs.summary
    assert "covers H,C,N,O" in obs.method_context
    assert "broader validation is not stated" in obs.method_context
    assert mandates.read_mandate(ws_ctx.workspace) is None


def test_a_method_proposal_cannot_cite_an_unloaded_version(study):
    obs = _write(study, **QMMM_WRITE, decisions_yours=[], decisions_proposed=[{
        "what": "functional", "references": [{"kind": "knowledge",
        "ref": "method:blyp_mt@v999", "claim": "functional"}]}])
    assert not obs.ok
    assert obs.error.code == "BASIS_REFERENCE_UNRESOLVED"
    assert _held(study) is None


def test_a_stated_cutoff_is_not_presented_as_a_validated_method_default(study):
    obs = _write(study, **{**QMMM_WRITE, "hamiltonian": {
        **QMMM_WRITE["hamiltonian"], "qm": {"method": "blyp_mt", "cutoff_ry": 85}}},
        decisions_yours=[])
    assert obs.ok, obs.summary
    assert "cutoff 85 Ry" in obs.method_context
    assert "cutoff 70 Ry" not in obs.method_context
    assert "mandate choice" in obs.method_context


def test_a_preparation_comment_can_also_cite_loaded_knowledge(included):
    made = _parametrised(included[0], molecule="LIG")
    obs = _write(included, decisions_proposed=[{
        "what": "preparation and method", "event": made, "references": [
            {"kind": "knowledge", "ref": "method:amber@v1", "claim": "force field"}]}])
    assert obs.ok, obs.summary
    prepared = _derived(included)
    assert len(prepared) == 1
    assert any(r.ref == "method:amber@v1" for r in prepared[0].references)


def test_the_first_mandate_prices_the_selected_region_before_partitioning(study):
    obs = _write(study, **QMMM_WRITE, decisions_yours=[])
    assert obs.ok, obs.summary
    assert "to 2 QM atoms" in obs.stage_prices["hot"]["basis"]
    assert "exponents are unmeasured" in obs.stage_prices["hot"]["basis"]


def test_preview_delivers_the_protocols_stage_evidence(ws_ctx):
    obs = REGISTRY.call("protocol_preview", ws_ctx, {"protocol": "mimic_qmmm_solvated_solute"})
    assert obs.ok, obs.summary
    protocol = obs.method_evidence["protocol"]
    basis = protocol["stage_basis"]["production"]
    assert "1000" in basis["rationale"] and "10000" in basis["rationale"]
    assert protocol["sources"][basis["source"]]["locator"]


def test_preview_distinguishes_engine_overrides_from_validated_defaults(ws_ctx, monkeypatch):
    from myrmidon.orchestration import preview

    monkeypatch.setattr(preview, "stages", lambda *args: [])
    obs = REGISTRY.call("protocol_preview", ws_ctx, {
        "protocol": "mimic_qmmm_solvated_solute",
        "overrides": {"production": {"&SYSTEM/CUTOFF": 85}}})
    assert obs.ok, obs.summary
    assert "method defaults" in obs.method_context
    assert obs.stage_overrides["production"]["&SYSTEM/CUTOFF"] == {
        "value": 85, "source": None, "validated_on": "not stated"}


def test_a_changed_hamiltonian_drops_the_previous_automatic_proposal(ws_ctx, tmp_path, monkeypatch):
    import yaml

    from myrmidon.knowledge.methods import MethodStore
    from myrmidon.orchestration.tools_mandate import MandateWriteParams, _method_evidence

    folder = tmp_path / "methods"
    folder.mkdir()
    alternative = MethodStore.builtin().get("blyp_mt").model_copy(update={"id": "alternative"})
    (folder / "alternative.yaml").write_text(yaml.safe_dump(alternative.model_dump(mode="json")))
    store = MethodStore(path=folder)
    monkeypatch.setattr(MethodStore, "default", classmethod(lambda cls: store))
    mandate = mandates.Mandate(question="q", system=mandates.System(
        hamiltonian={"qm": {"method": "blyp_mt"}}))
    _method_evidence(ws_ctx, mandate, MandateWriteParams(), {})
    assert len(mandate.decisions.proposed) == 1
    mandate.system.hamiltonian.qm.method = "alternative"
    _method_evidence(ws_ctx, mandate, MandateWriteParams(
        hamiltonian=mandate.system.hamiltonian), {})
    assert not mandate.decisions.proposed


def test_an_unchanged_automatic_method_proposal_survives_revision_once(ws_ctx):
    from myrmidon.orchestration.tools_mandate import MandateWriteParams, _method_evidence

    mandate = mandates.Mandate(question="q", system=mandates.System(hamiltonian="amber"))
    _method_evidence(ws_ctx, mandate, MandateWriteParams(), {})
    _method_evidence(ws_ctx, mandate, MandateWriteParams(
        hamiltonian=mandate.system.hamiltonian), {})
    assert len(mandate.decisions.proposed) == 1
    proposal = mandate.decisions.proposed[0]
    assert proposal.target == "hamiltonian.mm"
    assert [(r.kind, r.ref) for r in proposal.references] == [("knowledge", "method:amber@v1")]


def test_mandate_delivers_identifiable_method_sources_before_approval(study):
    obs = _write(study, **QMMM_WRITE, decisions_yours=[])
    assert obs.ok, obs.summary
    qm = next(m for m in obs.method_evidence["methods"] if m["kind"] == "qm")
    assert qm["values"]["cutoff_ry"]["source"]["locator"].startswith("https://")


def _deliverable_schema() -> str:
    from myrmidon.orchestration.tools_mandate import MandateWriteParams

    return MandateWriteParams.model_fields["deliverables"].description


def test_the_deliverable_schema_lists_every_property_under_what_it_takes():
    from myrmidon.analysis.observables import GROUPS, offered

    text = _deliverable_schema()
    unlisted = [name for group, names in GROUPS.items() for name in names
                if name in offered() and name not in text.split(f"{group}: ")[1].split("; ")[0]]
    assert unlisted == []


def test_the_deliverable_schema_states_each_statistic_once():
    from myrmidon.analysis.series import STATISTICS

    assert {name: _deliverable_schema().count(f"{name} (") for name in STATISTICS} == dict.fromkeys(
        STATISTICS, 1)


def test_native_import_without_manifest(ws_ctx):
    from myrmidon.core.mandate import compute_digest, read_mandate, record_approval
    from myrmidon.core.tool import REGISTRY

    ws = ws_ctx.workspace
    (ws.root / "source.inp").write_text("opaque scientific bytes\n")
    (ws.root / "source.tpr").write_bytes(b"compiled bytes")
    params = {"question": "run supplied input", "ceiling_core_h": 2,
        "stages": [{"name": "native", "kind": "native", "regime": "qmmm", "native": {
            "engine": "cpmd", "files": [
                {"source": "source.inp", "destination": "input.inp", "role": "cpmd_input"},
                {"source": "source.tpr", "destination": "run.tpr", "role": "tpr"}]}}]}
    obs = REGISTRY.call("mandate_write", ws_ctx, params)
    assert obs.ok, obs.summary
    held = read_mandate(ws)
    assert held.status == "ready" and held.system.manifest is None
    assert {file.kind for file in held.system.files if file.native_only} == {"cpmd_input", "tpr"}
    record_approval(ws, held, approver="researcher", via="terminal")
    (ws.root / "source.inp").write_text("external source changed")
    assert compute_digest(ws, held) == held.digest
    revised = REGISTRY.call("mandate_write", ws_ctx, {"revise": True, "reason": "new ceiling",
                                                      "ceiling_core_h": 3})
    assert revised.ok, revised.summary
    kept = read_mandate(ws)
    assert kept.method.stages[0].native.files == held.method.stages[0].native.files
    assert all(file.native_only for file in kept.system.files)


@pytest.mark.parametrize("shared", [False, True])
def test_native_enrollment_does_not_survive_its_inventory(ws_ctx, shared):
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.tool import REGISTRY

    ws = ws_ctx.workspace
    (ws.root / "input.inp").write_text("native bytes")
    roots = [{"path": "input.inp", "kind": "cpmd_input"}] * shared
    first = REGISTRY.call("mandate_write", ws_ctx, {"question": "q", "ceiling_core_h": 1,
        "system_files": roots, "stages": [{"name": "native", "kind": "native",
        "native": {"engine": "cpmd", "files": [{"source": "input.inp",
        "destination": "input.inp", "role": "cpmd_input"}]}}]})
    assert first.ok, first.summary
    assert [f.path for f in read_mandate(ws).system.files if not f.native_only] == (
        ["input.inp"] * shared)
    changed = REGISTRY.call("mandate_write", ws_ctx, {"revise": True, "stages": []})
    assert changed.ok, changed.summary
    assert len(read_mandate(ws).system.files) == int(shared)


@pytest.mark.parametrize("source,pin,refusal", [
    ("absent", None, "native file not found"),
    ("first", {"path": "first", "sha256": "0" * 64}, "supplied pin"),
])
def test_native_source_resolution_refusals(ws_ctx, source, pin, refusal):
    from myrmidon.orchestration.tools_mandate import MandateWriteParams, _native_sources

    (ws_ctx.workspace.root / "first").write_bytes(b"first bytes")
    params = MandateWriteParams(question="q", ceiling_core_h=2, stages=[{
        "name": "first", "kind": "native", "native": {"engine": "cpmd", "files": [{
            "source": source, "destination": "input", "role": "cpmd_input", "pin": pin}]}}])
    with pytest.raises(ValueError, match=refusal):
        _native_sources(ws_ctx, params, None)


def test_native_source_resolution_preserves_access_refusal(ws_ctx, tmp_path):
    from myrmidon.core.access import SessionPolicy
    from myrmidon.core.tool import Refused
    from myrmidon.orchestration.tools_mandate import MandateWriteParams, _native_sources

    source = tmp_path / "outside"
    source.write_bytes(b"not authorized")
    ws_ctx.policy = SessionPolicy(study=ws_ctx.workspace.root.resolve())
    params = MandateWriteParams(question="q", ceiling_core_h=2, stages=[{
        "name": "first", "kind": "native", "native": {"engine": "cpmd", "files": [{
            "source": str(source), "destination": "input", "role": "cpmd_input"}]}}])
    with pytest.raises(Refused) as refused:
        _native_sources(ws_ctx, params, None)
    assert {f.id for f in refused.value.findings} == {"ACCESS_OUTSIDE_SESSION"}


def test_native_stage_inventories_remain_independent(ws_ctx):
    from myrmidon.core.mandate import read_mandate

    ws = ws_ctx.workspace
    stages = []
    for name in ("first", "second"):
        (ws.root / name).write_bytes(name.encode())
        stages.append({"name": name, "kind": "native", "regime": "qmmm",
            "native": {"engine": "cpmd", "files": [{"source": name,
                "destination": "same.inp", "role": "cpmd_input"}]}})
    obs = REGISTRY.call("mandate_write", ws_ctx, {"question": "supplied stages",
                        "ceiling_core_h": 2, "stages": stages})
    assert obs.ok, obs.summary
    pins = [stage.native.files[0].pin for stage in read_mandate(ws).method.stages]
    assert [ws.resolve(pin.path).read_bytes() for pin in pins] == [b"first", b"second"]


@pytest.mark.parametrize("native_only", [False, True])
def test_compiled_atom_count_uses_shared_roots_only(ws_ctx, monkeypatch, native_only):
    from myrmidon.core.mandate import Mandate
    from myrmidon.engines.reading import Reading
    from myrmidon.engines.structure import prepare
    from myrmidon.orchestration import tools_mandate

    seen = []
    monkeypatch.setattr(prepare, "atom_count", lambda path: (seen.append(path),
                                                                 Reading(26))[1])
    mandate = Mandate(question="q", system={"files": [{"path": "input.gro",
        "kind": "structure", "native_only": native_only}]}, method={"stages": [{
        "name": "native", "kind": "native", "native": {"engine": "cpmd", "files": [
            {"source": "a", "destination": "a", "role": "companion"}]}}]})
    tools_mandate.compiled(ws_ctx, mandate, facts={})
    assert bool(seen) is not native_only
