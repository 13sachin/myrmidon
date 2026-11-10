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

from myrmidon.analysis.selection import SelectionFinding, mandate_selection
from myrmidon.core import mandate as mandates
from myrmidon.core.tool import REGISTRY

STAGES = [
    {"name": "em", "kind": "minimize"},
    {"name": "nvt", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
     "duration_ps": 100, "restraints": ["protein", "ligand"]},
    {"name": "npt", "kind": "dynamics", "ensemble": "NPT", "temperature_k": 300,
     "pressure_bar": 1, "duration_ps": 100, "restraints": ["protein", "ligand"]},
    {"name": "production", "kind": "dynamics", "ensemble": "NPT", "temperature_k": 300,
     "pressure_bar": 1, "duration_ps": 1000, "sampling_ps": 2},
]
LOCKS = [{"said": "over 1 ns", "locks": {"production.duration_ps": 1000}},
         {"said": "300 K", "locks": {"*.temperature_k": 300}},
         {"said": "restrained equilibration",
          "locks": {"nvt.restraints": ["protein", "ligand"],
                    "npt.restraints": ["protein", "ligand"]}}]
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
def test_a_selections_residues_are_a_number_or_a_range_as_the_structure_numbers_them(
        study, residues):
    _write(study, selections={"site": {"of": "protein", "residues": residues}})
    assert _held(study).system.resolved["site"].atoms == 2


@pytest.mark.parametrize("hamiltonian", ["mm", " MM ", "amber", {"mm": "amber"},
                                         {"mm": "amber99sb-ildn"}])
def test_a_hamiltonian_named_in_a_word_is_the_one_meant(study, hamiltonian):
    _write(study, hamiltonian=hamiltonian)
    assert _held(study).system.hamiltonian.mm == "amber"


def test_a_lock_of_nothing_on_a_list_field_is_an_empty_list(study):
    _write(study, decisions_yours=[*LOCKS, {"said": "unrestrained production",
                                           "locks": {"production.restraints": None}}])
    assert _held(study).decisions.yours[-1].locks == {"production.restraints": []}


def test_a_property_named_by_its_tools_word_is_the_one_meant(study):
    _write(study, deliverables=[{"name": "contact", "property": "mindist", "target": "ligand",
                                 "reference": "protein", "over": "production"}])
    assert _held(study).deliverables[0].property == "min_distance"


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
