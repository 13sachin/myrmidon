"""The MiMiC view of the system, made by mandate_write before anything is priced: grompp is
answered with its recorded output (tests/fixtures/mimic_topology/README.md)."""

import shutil
from itertools import groupby
from pathlib import Path

import pytest
from tests.conftest import complex_manifest, planted_system, write_study

from myrmidon.analysis.trajectory import residue_numbers_refused, universe
from myrmidon.core import mandate as mandates
from myrmidon.core.tool import REGISTRY

FIXTURES = Path(__file__).parents[3] / "fixtures"
TOPOLOGIES = FIXTURES / "mimic_topology"
AWKWARD_INCLUDES = [TOPOLOGIES / f"{kind}_Protein_chain_{chain}.itp"
                    for kind in ("topol", "posre") for chain in "LH"]
ACETONE_INCLUDES = [FIXTURES / "acetone" / name for name in ("acetone.itp", "amber03.ff")]
#: the files of the GROMACS force field the awkward topology includes, which no unit test
#: reads: the system's manifest is planted
FORCE_FIELD = [f"amber99sb-ildn.ff/{name}.itp" for name in ("forcefield", "tip3p", "ions")]
QMMM_STAGE = {"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
              "temperature_k": 300, "steps": 100,
              "qm_region": {"components": ["ligand"], "charge": 0, "padding_nm": 0.4}}


def _grompp_pp(pp: str | None = None, err: str | None = None, code: int = 0) -> dict:
    return {"returncode": code, "stderr": (TOPOLOGIES / err).read_text() if err else "",
            "writes": {"-pp": TOPOLOGIES / pp} if pp else {}}


# (the topology and structure, the files it includes, how grompp -pp answers (None: it is
# never called); the second mandate_write's error code, whether a mandate is written, how
# many times grompp preprocessed the topology, the view's files by name, the columns in which
# the view differs from what grompp wrote, the atoms MDAnalysis reads in the view's topology,
# whether a raw residue number is refused against what MiMiC reads)
@pytest.mark.parametrize(
    "system, includes, grompp, code, kept, preprocessed, files, columns, atoms, refused", [
        (("awkward.top", "awkward.gro"), AWKWARD_INCLUDES, _grompp_pp("awkward.pp.top"),
         None, True, 1, ["system.top", "view.json"], {2}, [303], True),
        ((FIXTURES / "acetone" / "acetone_alone.top", FIXTURES / "acetone" / "acetone_alone.gro"),
         ACETONE_INCLUDES, None, None, True, 0, ["view.json"], set(), [], False),
        (("missing_include.top", "awkward.gro"), AWKWARD_INCLUDES,
         _grompp_pp(err="missing_include.err", code=1),
         "HARNESS_CONVERSION_FAILED", False, 2, [], set(), [], False),
    ], ids=["insertion_codes_numbered", "all_integer_read_as_given", "grompp_cannot_preprocess"])
def test_the_mimic_view_changes_only_the_residue_column_and_is_made_once(
        ws_ctx, engine, system, includes, grompp, code, kept, preprocessed, files, columns,
        atoms, refused):
    topology, structure = (Path(f) if Path(f).is_absolute() else TOPOLOGIES / f for f in system)
    where = ws_ctx.workspace.stage("input")
    for path in includes:  # beside the topology before its manifest is planted
        (shutil.copytree if path.is_dir() else shutil.copy)(path, where / path.name)
    for name in FORCE_FIELD:  # the include walk finds them; the planted manifest is read
        (where / name).parent.mkdir(parents=True, exist_ok=True)
        (where / name).write_text("")
    planted = planted_system(ws_ctx, complex_manifest(), topology.read_text(),
                             structure.read_text())
    held = ws_ctx.workspace.resolve(planted["topology"])
    engine.answer("gromacs", "grompp", **(grompp or {}))
    write = {"system_files": [{"path": planted["structure"], "kind": "structure"},
                              {"path": planted["topology"], "kind": "topology"}],
             "hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                             "coupling": {"scheme": "mimic"}},
             "stages": [QMMM_STAGE]}
    first = REGISTRY.call("protocol_write", ws_ctx, write)
    again = REGISTRY.call("protocol_write", ws_ctx, write)
    if again.ok:
        write_study(ws_ctx, {"question": "Run QM/MM dynamics of the complex",
                             "ceiling_core_h": 500.0})
    written = [ws_ctx.workspace.resolve(a.path) for a in first.artifacts
               if a.role == "system_view"]
    copies = [p for p in written if p.suffix == ".top"]
    differs = {i for p in copies for was, now in zip(
        grompp["writes"]["-pp"].read_text().split("\n"), p.read_text().split("\n"), strict=True)
        for i, (a, b) in enumerate(zip(was.split(), now.split(), strict=True)) if a != b}
    read_by_mimic = next(iter(copies), held)
    assert (again.error.code if again.error else None,
            mandates.read_mandate(ws_ctx.workspace) is not None,
            len(engine.argv("gromacs", "grompp")), sorted(p.name for p in written),
            [a for a in again.artifacts if a.role == "system_view"], differs,
            [len(universe(p).atoms) for p in copies],
            bool(residue_numbers_refused(read_by_mimic, ["resid 184 and name CA"]))) == (
        code, kept, preprocessed, files, [], columns, atoms, refused)


INSERTION_CODED = [("183", "1"), ("184A", "2"), ("184", "3")]


# (the topology; each renumbered residue's number before and after, in atom order: none
# when every residue number is an integer and the topology is read as given)
@pytest.mark.parametrize("source, numbered", [
    ("mimic_topology/processed_Protein_chain_A.itp", INSERTION_CODED),
    ("mimic_topology/two_chains.top", INSERTION_CODED * 2),
    ("mimic_topology/waters.top", INSERTION_CODED),
    ("acetone/acetone.itp", []),
], ids=["insertion_code_beside_its_neighbour", "one_number_in_two_chains", "repeated_waters",
        "all_integer"])
def test_the_view_numbers_residues_in_atom_order(source, numbered):
    from myrmidon.engines.mimic.view import changed_beyond_residues, residue_numbered

    text = (FIXTURES / source).read_text()
    derived = residue_numbered(text)
    assert (derived is None) == (not numbered)
    rows = [(was.partition(";"), now.partition(";")) for was, now in
            zip(text.split("\n"), (derived or text).split("\n"), strict=True) if was != now]
    fields = [(was[0].split(), now[0].split()) for was, now in rows]
    assert [was[2] for was, now in rows] == [now[2] for was, now in rows]
    assert [a[:2] + a[3:] for a, _ in fields] == [b[:2] + b[3:] for _, b in fields]
    assert [key for key, _ in groupby((a[2], b[2]) for a, b in fields)] == numbered
    assert changed_beyond_residues(text, derived or text) == []
