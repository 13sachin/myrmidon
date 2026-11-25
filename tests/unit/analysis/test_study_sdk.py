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


def test_open_without_context_raises_study_error(monkeypatch):
    monkeypatch.delenv(study_sdk.CONTEXT_ENV, raising=False)
    with pytest.raises(StudyError):
        study_sdk.open()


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


def test_a_saved_figure_is_listed_for_the_harness(view, tmp_path):
    (tmp_path / "drawn.png").write_bytes(b"png")
    view.save_figure("drawn.png")
    assert json.loads((tmp_path / study_sdk.FIGURES).read_text()) == [str(tmp_path / "drawn.png")]

