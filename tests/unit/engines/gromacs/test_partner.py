"""The MM partner of a coupled run: the seed its compiled tpr states, and the classical
reruns, isolated moleculetypes and topology bundles a force-matching fit stands on."""

from pathlib import Path

import pytest

from myrmidon.engines.gromacs.itp import itp_rows, molecule_layout

GROMACS = Path(__file__).parents[3] / "fixtures" / "gromacs"
FM = Path(__file__).parents[3] / "fixtures" / "force_matching"


# (the dump of the classical compiled seed's tpr, recorded; the refusal)
@pytest.mark.parametrize("dump, codes", [("dump_s_solvated.out", ["SEED_INTEGRATOR_COUPLED"]),
                                         ("dump_s_acetone.out", [])],
                         ids=["compiled_for_mimic", "compiled_for_md"])
def test_a_classical_compiled_seed_refuses_a_tpr_compiled_for_mimic(ws_ctx, dump, codes):
    from myrmidon.core.simulation import Stage, pin_file
    from myrmidon.engines.gromacs.partner import seed_findings

    ws_ctx.process.answer("gromacs", "dump", stdout=(GROMACS / dump).read_text())
    pin = pin_file(ws_ctx.workspace, "run.tpr", b"compiled")
    stage = Stage(name="supplied", kind="task", seed={"files": [
        {"source": "run.tpr", "destination": "run.tpr", "role": "tpr", "pin": pin.model_dump()}]})
    assert [f.id for f in seed_findings(ws_ctx, None, stage, None)
            if f.severity == "block"] == codes


def _three_acetones(tmp_path, extra: str = "") -> Path:
    """The recorded acetone system with two more acetones laid out beside the first, so one
    copy can be given a moleculetype of its own."""
    for name in ("acetone.itp", "amber03.ff"):
        (tmp_path / name).symlink_to(FM / name)
    text = (FM / "acetone_equilibrated.top").read_text().replace("ACT 	           1",
                                                                 "ACT 3")
    top = tmp_path / "three.top"
    top.write_text(text.replace("#include \"acetone.itp\"", extra + "#include \"acetone.itp\""))
    return top


# (the atoms named, the atoms whose types are cloned, extra topology text) -> (the derived
# topology's molecules, the types cloned) or the refusal's code
@pytest.mark.parametrize("atoms,clone,extra,found", [
    (range(11, 21), (), "", ([("ACT", 1, 10), ("ACT_FM", 1, 10), ("ACT", 1, 10),
                              ("SOL", 506, 3)], {})),
    (range(1, 11), (1, 4), "", ([("ACT_FM", 1, 10), ("ACT", 2, 10), ("SOL", 506, 3)],
                                {"c": "c_FM", "o": "o_FM"})),
    (range(31, 34), (), "", "FM_ISOLATION_SETTLES"),
    (range(10, 12), (), "", "FM_ISOLATION_SPANS"),
    (range(1, 11), (1,), "[ pairtypes ]\nc hc 1 0.3 0.4\n", "FM_ATOMTYPE_OVERRIDDEN"),
])
def test_one_copy_of_a_molecule_becomes_a_moleculetype_of_its_own(tmp_path, atoms, clone,
                                                                  extra, found):
    from myrmidon.engines.gromacs.itp import IsolationRefused, expanded_topology, isolate_copy

    top = _three_acetones(tmp_path, extra)
    try:
        derived, _, _, _, types = isolate_copy(top, (), list(atoms), "ACT_FM",
                                               tmp_path / "isolated", list(clone))
    except IsolationRefused as exc:
        assert exc.code == found
        return
    text, missing = expanded_topology(derived)
    cloned = {f[0]: f[1] for mol, section, f in itp_rows(text)
              if section == "atomtypes" and f[0] in types.values()}
    assert (molecule_layout(text), types, missing) == (*found, [])
    # a clone keeps its parent's bonded type, so every bonded parameter still applies
    assert cloned == {clone_name: parent for parent, clone_name in types.items()}


# (the isolated topology's rerun as GROMACS wrote it, how its mdrun ended) -> its force
# difference or the refusal
@pytest.mark.parametrize("isolated,ended,found", [
    ("structure_rerun.trr", 0, 0.0),
    ("frame0_rerun.trr", 0, "FM_ISOLATION_NOT_EQUIVALENT"),
    ("structure_rerun.trr", 1, "FM_RERUN_FAILED"),
])
def test_an_isolated_copy_is_held_to_the_parents_forces(ws_ctx, engine, isolated, ended,
                                                        found):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.gromacs.partner import PARTNER
    from myrmidon.engines.partner import IsolationRequest

    root = ws_ctx.workspace.root
    top = _three_acetones(root)
    engine.answer("gromacs", "grompp", writes={"-o": "run input\n"})
    engine.answer("gromacs", "mdrun", writes={"-o": FM / "structure_rerun.trr"})
    engine.then("gromacs", "mdrun", writes={"-o": FM / isolated}, returncode=ended)
    request = IsolationRequest(top, FM / "acetone_equilibrated.gro", FM / "reference.mdp",
                               tuple(range(11, 21)), "ACT_FM", root / "isolated", 1e-5)
    try:
        assert PARTNER.isolate_moleculetype(ws_ctx, request).force_difference == found
    except Refused as exc:
        assert [f.id for f in exc.findings] == [found]


def test_a_classical_rerun_keeps_the_coupled_runs_interactions_and_drops_its_coupling():
    from myrmidon.engines.gromacs.partner import rerun_parameters

    values, _ = rerun_parameters(FM / "reference.mdp")

    assert {k: values.get(k) for k in ("integrator", "qmmm_grps", "constraints", "nstfout",
                                       "coulombtype", "rcoulomb", "rvdw")} == {
        "integrator": "md", "qmmm_grps": None, "constraints": "none", "nstfout": "1",
        "coulombtype": "PME", "rcoulomb": "1", "rvdw": "1"}


def test_a_rerun_that_would_still_run_the_coupled_integrator_is_refused(tmp_path):
    """GROMACS under the coupled integrator leaves the QM atoms' nonbonded forces out of what
    a fit subtracts (MiMiCPy fm refuses such a parameter file): a QM/MM key the classical
    single point does not drop is refused."""
    from myrmidon.core.tool import Refused
    from myrmidon.engines.gromacs.partner import rerun_parameters

    coupled = tmp_path / "coupled.mdp"
    coupled.write_text((FM / "reference.mdp").read_text() + "QMMMscheme = normal\n")
    with pytest.raises(Refused) as refused:
        rerun_parameters(coupled)
    assert [f.id for f in refused.value.findings] == ["FM_RERUN_COUPLED"]


def _study(root: Path) -> Path:
    """A system topology whose ligand, its cloned atom types and its position restraints are
    included from beside it and from a sibling directory, with a force-field library's
    include found only on GROMACS's search path (``root/library``)."""
    files = {
        "library/lib.ff/forcefield.itp": "[ defaults ]\n1 2 yes 0.5 0.8333\n",
        "study/system/system.top": '#include "lib.ff/forcefield.itp"\n'
                                   '#include "../ligand/LIG.itp" ; the ligand\n'
                                   '#ifdef POSRES\n#include "posre.itp"\n#endif\n'
                                   "[ system ]\nx\n[ molecules ]\nLIG 1\n",
        "study/system/posre.itp": "[ position_restraints ]\n1 1 1000 1000 1000\n",
        "study/ligand/LIG.itp": '#include "LIG_atomtypes.itp"\n[ moleculetype ]\nLIG 3\n'
                                '[ atoms ]\n1 X 1 LIG A1 1 0.0 1.0\n\n',
        "study/ligand/LIG_atomtypes.itp": "[ atomtypes ]\nX_FM X 0 0 A 0.3 0.4\n",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root / "study" / "system" / "system.top"


# (a file of the study removed) -> (the bundle's files, the bundle topology's includes as
# written), or the refusal: every study-local include travels with the topology, named within
# the bundle; the force-field library's stays grompp's to find
@pytest.mark.parametrize("removed,found", [
    ("", ({"ligand/LIG.itp", "ligand/LIG_atomtypes.itp", "system/posre.itp",
           "system/system.top"}, ["lib.ff/forcefield.itp", "../ligand/LIG.itp", "posre.itp"])),
    ("study/system/posre.itp", "FM_TOPOLOGY_BUNDLE_BROKEN"),
])
def test_a_candidate_topology_is_bundled_with_every_file_it_includes(ws_ctx, tmp_path, removed,
                                                                    found):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.gromacs.itp import topology_includes
    from myrmidon.engines.gromacs.partner import PARTNER

    top = _study(tmp_path)
    ws_ctx.engines["gromacs"].data_dir = str(tmp_path / "library")
    if removed:
        (tmp_path / removed).unlink()
    bundle = tmp_path / "bundle"
    try:
        staged, written = PARTNER.bundle_topology(ws_ctx, top, bundle)
    except Refused as exc:
        assert [f.id for f in exc.findings] == [found]
        return
    assert ({str(p.relative_to(bundle)) for p in written},
            [inc for by, inc, _, _ in topology_includes(staged) if by == staged.resolve()]
            ) == found
