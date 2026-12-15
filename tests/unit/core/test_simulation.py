"""The simulation protocol as typed physics: what a stage, a Hamiltonian, a selection and a
seed accept, and the protocol a study reads from its own file."""

from pathlib import Path

import pytest

from myrmidon.core.manifest import SelectionDefinition
from myrmidon.core.simulation import Hamiltonian, Stage

# (a Hamiltonian as a call writes it, the MM method it names — "" left to the topology)
HAMILTONIANS = [("mm", ""), (" MM ", ""), ("classical", ""), ("amber", "amber"),
                ({"mm": "amber"}, "amber"), ({"mm": "amber99sb-ildn"}, "amber99sb-ildn")]


@pytest.mark.parametrize("given,mm", HAMILTONIANS)
def test_a_hamiltonian_named_in_a_word_is_read_as_its_method(given, mm):
    assert Hamiltonian.model_validate(given).mm == mm


# (a selection's residues as a call writes them, as read): a number or a range, as words
@pytest.mark.parametrize("given", [["1"], ["1-163"], ["A:57", "A:HIS57"]])
def test_a_selections_residues_are_read_as_written(given):
    assert SelectionDefinition.model_validate({"of": "protein", "residues": given}).residues \
        == given


def test_qm_region_accepts_an_inline_residue_selection():
    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.core.simulation import QMRegion

    region = QMRegion.model_validate({"components": ["ligand", {
        "of": "protein", "residues": ["A:42A"], "atoms": "sidechain"}]})
    assert region.components[1] == SelectionDefinition(
        of="protein", residues=["A:42A"], atoms="sidechain")


@pytest.mark.parametrize("destinations,valid", [
    (["input.inp", "run.tpr", "data/one.psp", "data/two.psp"], True),
    (["../input.inp"], False), (["/input.inp"], False), (["a\\b"], False),
    (["a//b"], False), (["a/./b"], False), (["."], False), ([""], False),
    (["same", "same"], False), (["a", "a/b"], False),
])
def test_supplied_destinations(destinations, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.simulation import StageSeed

    with nullcontext() if valid else pytest.raises(ValidationError):
        StageSeed(files=[{"source": "source", "destination": name, "role": "companion"}
                         for name in destinations])



def test_empty_boundary_schema_preserves_legacy_body_and_explicit_pairs_roundtrip():
    from myrmidon.core.simulation import QMRegion

    region = QMRegion(components=["solute"], charge=0)
    assert "boundaries" not in region.model_dump(mode="json")
    pair = {"core": {"of": "fragment", "name": "CB"},
            "cap": {"of": "fragment", "name": "CA"}}
    specified = QMRegion(components=["solute"], boundaries=[pair])
    assert specified.model_dump(mode="json")["boundaries"] == [
        {key: {**value, "residue": ""} for key, value in pair.items()}]
    assert specified.charge is None and specified.multiplicity is None


@pytest.mark.parametrize("lmax", [{"C": "p"}, {"C": "X"}])
def test_an_lmax_cpmd_reads_as_no_channel_is_refused(lmax):
    """CPMD reads the channel letter case-sensitively: a lowercase one is no channel."""
    from pydantic import ValidationError

    from myrmidon.core.simulation import QM

    with pytest.raises(ValidationError):
        QM(method="blyp_mt", pseudopotential_lmax=lmax)



@pytest.mark.parametrize("schema", [2, 3])
def test_a_mandate_cannot_supply_a_missing_protocol(ws_ctx, schema):
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.workspace import MANDATE_FILE

    (ws_ctx.workspace.root / MANDATE_FILE).write_text(
        f"schema: {schema}\nmethod: {{stages: [{{name: em, kind: energy_minimization}}]}}\n")
    assert read_protocol(ws_ctx.workspace) is None


ONE_STATE = {"kind": "single_state", "state": "bound", "production": ["sampled"],
             "primary": [{"stage": "sampled", "deliverable": "energy"}]}


# A topology path can also be the name of a stage. Only the file supplies parameters.
@pytest.mark.parametrize("design,paths,topology", [
    (None, [], ""),
    ({**ONE_STATE, "production": ["em"],
      "primary": [{"stage": "em", "deliverable": "energy"}]}, [], ""),
    (None, ["parent.top", "em"], "em"),
])
def test_a_protocol_file_is_read_back_as_written_and_stands_over_the_mandate(
        ws_ctx, design, paths, topology):
    import yaml

    from myrmidon.core.lineage import stage_parameters
    from myrmidon.core.observable import Observable
    from myrmidon.core.simulation import (
        SimulationSpec,
        Stage,
        read_protocol,
        write_protocol,
    )
    from myrmidon.core.workspace import MANDATE_FILE, PROTOCOL_FILE

    (ws_ctx.workspace.root / MANDATE_FILE).write_text(
        "schema: 3\nquestion: q\nmethod: {stages: [{name: other, kind: energy_minimization}]}\n")
    files = []
    for path in paths:
        (ws_ctx.workspace.root / path).write_text(path)
        files.append({"path": path, "kind": "topology"})
    written = write_protocol(ws_ctx.workspace, SimulationSpec(
        system={"files": files},
        hamiltonian=Hamiltonian(mm="amber"),
        stages=[Stage(name="em", kind="energy_minimization", restraints=["protein"],
                      parameters_from=topology)],
        observables={"energy": Observable(property="potential_energy", over="em")},
        workflow={"kind": "qmmm", "design": design} if design is not None else None))
    on_file = yaml.safe_load((ws_ctx.workspace.root / PROTOCOL_FILE).read_text())
    read = read_protocol(ws_ctx.workspace)
    assert (read, on_file.get("workflow")) == (
        written, {"kind": "qmmm", "design": design} if design is not None else None)
    assert stage_parameters(ws_ctx.workspace, read, read.stage("em")) == (topology or None, "")


def _pin(name: str, digit: str) -> dict:
    return {"path": f"system/{name}.json", "sha256": digit * 64}


MD = {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
      "steps": 10, "restraints": ["protein"]}
SAMPLED = {**MD, "name": "sampled", "sampling_ps": 1}
HELD = {"hamiltonian": {"mm": "amber"}, "system": {"resolved": {"protein": _pin("protein", "0")}},
        "stages": [MD, SAMPLED]}


# (the protocol's part written again, as it is then; whether a stage prepared before stands):
# what is measured over a stage that states its sampling, the atoms only a measurement
# names, or the question asked, is not what is run; an observable over a stage that states
# none sets its frames; the guided design says what answers the question, not what is run
@pytest.mark.parametrize("part,written,stands", [
    ("workflow", {"kind": "qmmm", "design": ONE_STATE}, True),
    ("observables", {"energy": {"property": "potential_energy", "over": "sampled"}}, True),
    ("observables", {"energy": {"property": "potential_energy", "over": "md"}}, False),
    ("system", {"selections": {"pocket": {"of": "protein", "residues": ["57"]}},
                "resolved": {"protein": _pin("protein", "0"), "pocket": _pin("pocket", "1")}},
     True),
    ("system", {"resolved": {"protein": _pin("protein", "2")}}, False),
    ("stages", [{**MD, "temperature_k": 310}, SAMPLED], False),
    ("hamiltonian", {"mm": "charmm36"}, False),
    ("question", "Another question", True),
])
def test_a_stage_prepared_stands_while_what_is_simulated_is_unchanged(ws_ctx, part, written,
                                                                       stands):
    from myrmidon.core.simulation import SimulationSpec, protocol_digest, write_protocol

    ws = ws_ctx.workspace
    write_protocol(ws, SimulationSpec.model_validate(HELD))
    under = protocol_digest(ws)
    write_protocol(ws, SimulationSpec.model_validate({**HELD, part: written}))
    assert (protocol_digest(ws) == under) == stands


# (a stage's list value, the lock stated, whether it holds): a mapping is compared by its
# content, whatever the order of its keys
LIST_LOCKS = [
    ([{"core": "C1", "cap": "H1"}], [{"cap": "H1", "core": "C1"}], True),
    ([{"core": "C1", "cap": "H1"}], [{"core": "C2", "cap": "H1"}], False),
    ([{"a": {"y": 1, "x": [{"q": 1, "p": 2}]}}], [{"a": {"x": [{"p": 2, "q": 1}], "y": 1}}],
     True),
    ([{"target": "protein", "atoms": "heavy"}], ["protein"], True),
    ([{"target": "protein", "atoms": None}], [{"target": "protein"}], True),
    ([{"target": "protein", "atoms": "heavy", "k_kj_mol_nm2": 1000.0}],
     [{"atoms": "heavy", "k_kj_mol_nm2": 1000, "target": "protein"}], True),
    ([1000.0], [1000], True),
    ([{"target": "protein", "atoms": "heavy", "k_kj_mol_nm2": 1000.0}],
     [{"target": "protein", "atoms": "heavy", "k_kj_mol_nm2": 500}], False),
]


@pytest.mark.parametrize("value,constraint,held", LIST_LOCKS)
def test_a_list_lock_holds_whatever_the_key_order_of_its_mappings(value, constraint, held):
    from myrmidon.core.simulation import holds

    assert holds(value, constraint) is held


# (the lock's constraint, the field it is on, whether it reads as a list)
LOCK_WORDS = [
    (["protein"], "restraints", True),
    ([{"core": "C1", "cap": "H1"}], "qm_region.boundaries", True),
    (["ligand", "protein"], "qm_region.components", True),
    (["NVT", "NPT"], "ensemble", False),
    ([{"core": "C1", "cap": "H1"}], "", True),
]


@pytest.mark.parametrize("constraint,field,listed", LOCK_WORDS)
def test_a_lock_on_a_list_field_reads_as_that_list_and_a_choice_as_one_of(
        constraint, field, listed):
    from myrmidon.core.simulation import constraint_words

    words = constraint_words(constraint, field)
    assert (words.startswith("["), words.startswith("one of")) == (listed, not listed)


_MD = {"name": "run", "kind": "molecular_dynamics", "duration_ps": 1.0}


@pytest.mark.parametrize("stage,holds", [
    ({**_MD, "ensemble": "NVT", "temperature_k": 300.0}, True),
    ({**_MD, "ensemble": "NPT", "temperature_k": 300.0, "pressure_bar": 1.0}, True),
    ({**_MD, "ensemble": "NVT", "temperature_k": {"to_k": 300.0}}, False),
    ({**_MD, "ensemble": "NVE"}, False),
    ({"name": "relax", "kind": "energy_minimization"}, False),
])
def test_a_stage_holds_a_temperature_when_thermostatted_at_a_constant_target(stage, holds):
    assert Stage.model_validate(stage).holds_temperature is holds


# (the QM part as stated, as the approval reads it): a choice per element reads element=value
QM_WORDS = [
    ({"functional": "BLYP", "cutoff_ry": 70}, "functional BLYP at 70 Ry"),
    ({"method": "blyp_mt", "pseudopotential_species": {"Mg": "Mg_MT.psp", "O": "O_MT.psp"}},
     "blyp_mt species Mg=Mg_MT.psp, O=O_MT.psp"),
]


@pytest.mark.parametrize("stated,words", QM_WORDS)
def test_the_qm_part_reads_each_elements_choice_as_element_and_value(stated, words):
    from myrmidon.core.simulation import QM

    assert QM.model_validate(stated).describe() == words


def test_a_qm_region_the_stage_before_stated_reads_as_the_same_region():
    from myrmidon.core.simulation import stage_words

    stage = Stage.model_validate({"name": "anneal", "kind": "molecular_dynamics",
                                  "regime": "qmmm", "ensemble": "NVE", "steps": 10,
                                  "qm_region": {"components": ["ligand"], "charge": 0}})
    alone = stage_words(stage.model_copy(update={"qm_region": None}))
    assert (stage_words(stage).startswith(alone + ", QM: ligand, charge 0"),
            stage_words(stage, same_qm=True)) == (True, alone + ", same QM region")


def _pose_stages(release_from: str = "A_on", extra: list[dict] | None = None) -> list[dict]:
    """Two candidates' density-guided refinements and their releases, A's release starting
    from ``release_from``."""
    md = {"kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
          "duration_ps": 10}
    return [{**md, "name": "A_on"}, {**md, "name": "A_off", "starts_from": release_from},
            {**md, "name": "B_on"}, {**md, "name": "B_off", "starts_from": "B_on"},
            *(extra or [])]


def _ligand_placement(**stated) -> dict:
    """A pose screen over the stages of ``_pose_stages``, as ``stated`` words it otherwise."""
    return {"ligand": "ligand", "pocket": "pocket",
            "candidates": {"A": {"refine": "A_on", "release": ["A_off"]},
                           "B": {"refine": "B_on", "release": ["B_off"]}},
            "maps": "half_maps", "work_map": "maps/half1.mrc", "reserved_map": "maps/half2.mrc",
            **stated}


_HELD_BY_RESTRAINT = _pose_stages(extra=[])
_HELD_BY_RESTRAINT[1] = {**_HELD_BY_RESTRAINT[1], "restraints": [{"target": "protein"}]}

# (the stages, the pose screen stated over them; whether the protocol holds): each release
# continues from its own candidate's refinement and restrains nothing, each stage is a
# candidate's alone and exists, and the maps are two files for half-maps and one for a full map
@pytest.mark.parametrize("stages,screen,valid", [
    (_pose_stages(), _ligand_placement(), True),
    (_pose_stages("B_on"), _ligand_placement(), False),
    (_HELD_BY_RESTRAINT, _ligand_placement(), False),
    (_pose_stages(), _ligand_placement(candidates={
        "A": {"refine": "A_on", "release": ["A_off"]},
        "B": {"refine": "B_on", "release": ["B_gone"]}}), False),
    (_pose_stages(), _ligand_placement(maps="full_map"), False),
    (_pose_stages(), _ligand_placement(reserved_map="maps/half1.mrc"), False),
    (_pose_stages(), _ligand_placement(reserved_map="./maps/half1.mrc"), False),
    (_pose_stages(), _ligand_placement(candidates={
        "A": {"refine": "A_on", "release": ["A_off"]},
        "B": {"refine": "A_on", "release": ["A_off"]}}), False),
])
def test_a_ligand_placement_releases_each_candidate_from_its_own_refinement(stages, screen, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.simulation import SimulationSpec

    with nullcontext() if valid else pytest.raises(ValidationError):
        spec = SimulationSpec.model_validate({
            "stages": stages, "workflow": {"kind": "ligand_placement", "design": screen}})
        assert spec.guided_design()["workflow"]["kind"] == "ligand_placement"


def test_a_ligand_placement_names_each_map_by_one_workspace_path():
    from myrmidon.workflows.ligand_placement.spec import CryoEMPoseDesign

    design = CryoEMPoseDesign.model_validate(_ligand_placement(
        work_map="./maps/half_1.mrc", reserved_map="./maps/half_2.mrc"))
    assert (design.work_map, design.reserved_map) == ("maps/half_1.mrc", "maps/half_2.mrc")


@pytest.mark.parametrize("kind,key,second_field", [
    (None, None, False),
    ("qmmm", "design", False),
    ("force_matching", "workflow", False),
    (None, None, True),
    ("qmmm", None, True),
])
def test_an_approval_keeps_each_guided_design_a_protocol_states(kind, key, second_field):
    from pydantic import ValidationError
    from tests.unit.workflows.test_force_matching import CALIBRATION, criteria

    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.orchestration.protocol import ProtocolStatement
    from myrmidon.workflows.force_matching.spec import ForceMatchingDesign

    designs = {"qmmm": ONE_STATE, "force_matching": CALIBRATION}
    stated = {"stages": [{"name": "sampled", "kind": "energy_minimization"}],
              "workflow": {"kind": kind, "design": designs[kind]} if kind else None}
    if kind == "force_matching":
        stated["criteria"] = criteria(0.2)
    if second_field:
        for model in (SimulationSpec, ProtocolStatement):
            with pytest.raises(ValidationError) as exc:
                model.model_validate({**stated, "force_matching": CALIBRATION})
            assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [
                (("force_matching",), "extra_forbidden")]
        return
    spec = SimulationSpec.model_validate(stated)
    design = spec.guided_design()
    if kind == "force_matching":
        assert sorted(design) == ["criteria_digest", key]
        assert design["criteria_digest"] == stated["criteria"].digest
        assert ForceMatchingDesign.model_validate(design[key]["design"]) == spec.workflow.design
    else:
        assert (sorted(design) if design is not None else None) == ([key] if key else None)
    if kind == "qmmm":
        assert design[key] == ONE_STATE


LAYOUTS = Path(__file__).parents[2] / "fixtures" / "protocol_layouts"


# Each protocol reads to the stored design, baseline, stage digest and review digests.
# Writing the protocol as read reproduces the fixture's bytes.
@pytest.mark.parametrize("name", ["no_design", "single_state", "comparison",
                                  "force_matching", "placement"])
def test_a_protocol_on_disk_keeps_its_bytes_design_and_digests(ws_ctx, name):
    import json

    from myrmidon.core import mandate
    from myrmidon.core.simulation import read_protocol, write_protocol
    from myrmidon.core.workspace import PROTOCOL_FILE
    from myrmidon.orchestration.report import review_snapshot

    ws = ws_ctx.workspace
    held = json.loads((LAYOUTS / "expected.json").read_text())[name]
    written = (LAYOUTS / f"{name}.yaml").read_bytes()
    (ws.root / PROTOCOL_FILE).write_bytes(written)

    spec = read_protocol(ws)
    assert {"guided_design": spec.guided_design(), "baseline": mandate.protocol_baseline(ws),
            "simulation_digest": spec.simulation_digest(),
            "reviews": {checkpoint: review_snapshot(ws_ctx, checkpoint)["digest"]
                        for checkpoint in ("pre_spend", "post_analysis")}} == {
        key: held[key] for key in ("guided_design", "baseline", "simulation_digest", "reviews")}
    write_protocol(ws, spec)
    assert (ws.root / PROTOCOL_FILE).read_bytes() == written


# A protocol states the current schema and at most one workflow design.
@pytest.mark.parametrize("edit,read", [
    ({}, True),
    ({"schema": None}, False),
    ({"schema": 1}, False),
    ({"schema": 3}, False),
    ({"schema": "3"}, False),
    ({"cryoem_pose": _ligand_placement()}, False),
    ({"force_matching": {}}, False),
    ({"active_site": ONE_STATE}, False),
    ({"stages": [{"name": "sampled", "kind": "force_matching"}]}, False),
    ({"stages": [{"name": "sampled", "kind": "parameter_fit"}]}, False),
    ({"stages": [{"name": "sampled", "kind": "energy_minimization", "fit_mode": None}]}, False),
])
def test_a_protocol_schema_is_written_and_a_later_one_refused(ws_ctx, edit, read):
    from contextlib import nullcontext

    import yaml

    from myrmidon.core.simulation import SimulationSpec, read_protocol, write_protocol
    from myrmidon.core.workspace import PROTOCOL_FILE
    from myrmidon.errors import WorkspaceError

    ws = ws_ctx.workspace
    path = ws.root / PROTOCOL_FILE
    write_protocol(ws, SimulationSpec.model_validate({
        "stages": [{"name": "sampled", "kind": "energy_minimization"}],
        "workflow": {"kind": "qmmm", "design": ONE_STATE}}))
    on_file = yaml.safe_load(path.read_text())
    assert (on_file["schema"], on_file["workflow"]["kind"]) == (2, "qmmm")
    changed = {k: v for k, v in (on_file | edit).items() if v is not None}
    path.write_text(yaml.safe_dump(changed, sort_keys=False))
    written = path.read_bytes()

    with nullcontext() if read else pytest.raises(WorkspaceError):
        assert read_protocol(ws).guided_design() == {"design": ONE_STATE}
    assert path.read_bytes() == written
