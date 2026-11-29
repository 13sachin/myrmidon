import ast
import json
from pathlib import Path

import pytest

import myrmidon_study as study_sdk
from myrmidon_study import StudyError

#: three residues of two atoms each, one frame
PDB = "".join(f"ATOM  {i:5d} {name:<4} {res} A{resid:4d}    {x:8.3f}   0.000   0.000  1.00  0.00"
              f"           {name[0]}\n"
              for i, (name, res, resid, x) in enumerate([
                  ("N", "ALA", 1, 0.0), ("CA", "ALA", 1, 1.5), ("C1", "LIG", 2, 3.0),
                  ("H1", "LIG", 2, 4.0), ("O", "HOH", 3, 6.0), ("H1", "HOH", 3, 7.0)], 1)
              ) + "END\n"


def test_the_sdk_imports_nothing_of_the_harness():
    tree = ast.parse(Path(study_sdk.__file__).read_text())
    imported = {alias.name.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom) and node.module}
    assert "myrmidon" not in imported


@pytest.fixture
def view(tmp_path, monkeypatch):
    """A script's view of a study, run in ``tmp_path``."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    context = {"root": str(tmp_path), "study": "s",
               "selections": {"ligand": {"heavy": "index 2:3 and not name H*",
                                         "all": "index 2:3"}},
               "residues": {"A:HOH3": {"residue_index": 2}},
               "stages": {"npt": {"files": {}, "energy_terms": ["Density", "Volume"]}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    return study_sdk.open(tmp_path / "_myrmidon_study.json")


def test_select_resolves_manifest_components_and_deposited_residues(view, tmp_path):
    import MDAnalysis as mda

    u = mda.Universe(str(tmp_path / "three.pdb"))
    assert (list(view.select(u, "ligand").indices),
            list(view.select(u, residue="A:HOH3", atoms="all").indices)) == ([2], [4, 5])


def test_an_unknown_energy_term_is_refused_with_the_menu(view):
    with pytest.raises(StudyError) as refused:
        view.energy("npt", ["Densty"])
    assert refused.value.names == ["Density", "Volume"]


def test_an_unknown_subsystem_is_refused_with_the_names_held(view, tmp_path):
    import MDAnalysis as mda

    with pytest.raises(StudyError) as refused:
        view.select(mda.Universe(str(tmp_path / "three.pdb")), "protein")
    assert refused.value.names == ["ligand"]


def test_recorded_values_merge_into_the_results_file(view, tmp_path):
    import numpy as np

    view.record(a=1)
    view.record(b=np.float64(2.5))
    assert json.loads((tmp_path / study_sdk.RESULTS).read_text()) == {"a": 1, "b": 2.5}


def test_save_atom_vectors_records_hashed_artifact(tmp_path, monkeypatch):
    """Vectors a script saved cite the file they were computed from by the hash it was
    handed with: the harness keeps them as an artifact while that file stands, and not once
    it has changed; a file the script was not handed cannot be cited."""
    import hashlib

    from myrmidon.execution.study_context import atom_vectors

    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    handed = {"three.pdb": hashlib.sha256(PDB.encode()).hexdigest()}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(
        {"root": str(tmp_path), "study": "s", "handed": handed}))
    view = study_sdk.open(tmp_path / "_myrmidon_study.json")

    saved = view.save_atom_vectors("residual", [3, 4], [[0.1, 0.0, 0.0], [0.0, -0.2, 0.0]],
                                   quantity="force residual", unit="kJ/mol/nm",
                                   sources=[tmp_path / "three.pdb"])
    kept, unkept = atom_vectors(tmp_path, tmp_path)
    (tmp_path / "three.pdb").write_text(PDB + "REMARK changed\n")

    assert (saved.name, json.loads(saved.read_text())["sources"],
            [(a.role, a.path, a.sha256) for a in kept], unkept,
            [a.path for a in atom_vectors(tmp_path, tmp_path)[0]],
            _refusal(lambda: view.save_atom_vectors("other", [1], [[0, 0, 1]], quantity="d",
                                                    unit="nm", sources=["absent.gro"]))) == (
        "residual.vectors.json", handed,
        [("atom_vectors", "residual.vectors.json",
          hashlib.sha256(saved.read_bytes()).hexdigest())], {}, [], "SOURCE_NOT_HANDED")


def _refusal(act) -> str:
    """The code a call of the study view is refused with; "" when it is not."""
    try:
        act()
    except StudyError as exc:
        return exc.code
    return ""


#: (the manifest the run's atoms are, the selections resolved for another manifest, unwrap,
#: the code the selection is refused with): a Universe is selected in by the selections of
#: its own atoms; one with no bonds is not made whole
TOPOLOGY = [
    ("m1", {}, False, ""),
    ("m2", {"m2": {"ligand": {"all": "index 2:3"}}}, False, ""),
    ("m2", {}, False, "UNIVERSE_TOPOLOGY_MISMATCH"),
    ("m1", {}, True, "UNWRAP_BONDS_ABSENT"),
]


@pytest.mark.parametrize(("manifest", "others", "unwrap", "code"), TOPOLOGY)
def test_sdk_select_and_unwrap_enforce_topology_identity_and_bond_presence(
        tmp_path, monkeypatch, manifest, others, unwrap, code):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    context = {"root": str(tmp_path), "selections_manifest": "m1", "run_selections": others,
               "selections": {"ligand": {"all": "index 2:3"}},
               "stages": {"md": {"run_id": "md@ev-1", "manifest": manifest, "files": {
                   "run_input": ["three.pdb"], "trajectory": ["three.pdb"]}}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    s = study_sdk.open(tmp_path / "_myrmidon_study.json")
    assert _refusal(lambda: s.select(s.universe("md", unwrap=unwrap), "ligand",
                                     atoms="all")) == code


@pytest.mark.parametrize(("run", "opened"), [
    (None, "md@ev-2"), ("md@ev-1", "md@ev-1"), ("ev-1", "md@ev-1"), ("ev-2", "md@ev-2")])
def test_a_replica_of_a_stage_is_opened_by_its_run(tmp_path, monkeypatch, run, opened):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    files = {"run_input": ["three.pdb"], "trajectory": ["three.pdb"]}
    context = {"root": str(tmp_path), "stages": {"md": {"run_id": "md@ev-2", "files": files}},
               "runs": {"md@ev-1": {"stage": "md", "files": files},
                        "md@ev-2": {"stage": "md", "files": files}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    s = study_sdk.open(tmp_path / "_myrmidon_study.json")
    assert s.universe("md", run=run, unwrap=False)._myrmidon_run_id == opened


def test_the_universe_of_a_coupled_stage_holds_the_qm_regions_bonds_and_charges(
        tmp_path, monkeypatch):
    import shutil

    monkeypatch.chdir(tmp_path)
    shutil.copytree(Path(__file__).parents[2] / "fixtures" / "mimic_stage", tmp_path / "prod")
    files = {"analysis_topology": ["prod/production.pp.top"],
             "run_input": ["prod/production.tpr"],
             "trajectory": ["prod/01_production/production.trr"]}
    context = {"root": str(tmp_path), "stages": {"production": {
        "run_id": "production@ev-1", "files": files, "topology_format": "ITP"}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    u = study_sdk.open(tmp_path / "_myrmidon_study.json").universe("production")
    region = u.select_atoms("resname BEN")
    assert (len(u.trajectory), len(region.intra_bonds), len(region.intra_angles),
            round(float(region.charges.sum()), 3)) == (3, 18, 27, 1.0)


def test_a_coupled_stage_whose_topology_was_refused_is_not_opened_on_its_run_input(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    context = {"root": str(tmp_path), "stages": {"production": {
        "run_id": "production@ev-1", "analysis_topology_refused": "no preprocessed topology",
        "files": {"run_input": ["three.pdb"], "trajectory": ["three.pdb"]}}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    s = study_sdk.open(tmp_path / "_myrmidon_study.json")
    assert _refusal(lambda: s.universe("production", unwrap=False)) == (
        "ANALYSIS_TOPOLOGY_MISMATCH")
