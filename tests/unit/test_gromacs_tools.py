"""End-to-end GROMACS tool chain against the mock gmx binary."""

import time
from pathlib import Path

import pytest
from tests.unit.findings_catalog import blocking

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.gromacs.itp import parse_itp_atoms
from myrmidon.engines.structure import pdb_atom_line

GOOD_MDP = (
    "integrator = md\ndt = 0.002\nconstraints = h-bonds\nnsteps = 5000\n"
    "tcoupl = v-rescale\nref_t = 300\ntau_t = 0.1\ntc_grps = System\n"
    "coulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n"
)
# Same but no thermostat: plants exactly one advisory finding.
NVE_MDP = (
    "integrator = md\ndt = 0.002\nconstraints = h-bonds\nnsteps = 5000\n"
    "coulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n"
)


def _write_pdb(ws):
    stage = ws.stage("fetch")
    pdb = stage / "input.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00\n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00\n"
        "END\n"
    )
    return ws.relpath(pdb)


def _wait_for_job(ctx, job_id, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        obs = REGISTRY.call("job_status", ctx, {"job_id": job_id})
        if obs.state in ("COMPLETED", "FAILED", "CANCELLED"):
            return obs
        time.sleep(0.1)
    raise AssertionError("job never finished")


EM_MDP = (
    "integrator = steep\nemtol = 100.0\nemstep = 0.01\nnsteps = 50000\n"
    "cutoff-scheme = Verlet\nnstlist = 1\ncoulombtype = PME\nrcoulomb = 1.0\n"
    "rvdw = 1.0\npbc = xyz\n"
)


def test_energy_statistics_are_read_from_the_edr(ws_ctx):
    ws = ws_ctx.workspace
    run_stage = ws.stage("run")
    (run_stage / "md.edr").write_text("MOCKEDR\n")
    obs = REGISTRY.call(
        "observable_measure",
        ws_ctx,
        {"edr": ws.relpath(run_stage / "md.edr"), "terms": ["Potential", "Temperature"]},
    )
    assert obs.ok, obs.summary
    assert set(obs.terms) == {"Potential", "Temperature"}
    pot = obs.terms["Potential"]
    # mock writes -4200 + 0.5*t over 10 ps → drift 0.5/ps = 500/ns
    assert abs(pot.mean - (-4197.5)) < 1e-6
    assert abs(pot.drift_per_ns - 500.0) < 1e-6
    assert pot.n_points == 11
    assert obs.terms["Temperature"].unit == "K"
    assert obs.time_span_ps == 10.0


def test_a_run_account_is_booked_and_named(ws_ctx):
    """One user, several allocations: a submission may name the account it bills, the
    job spec carries it to the backend, and the budget line says so before the run."""
    from myrmidon.execution.accounting import budget_warnings
    from myrmidon.tools.stage import StageRunParams

    res = StageRunParams(stage="x", account="project_b").resources()
    assert res.account == "project_b"
    assert StageRunParams(stage="x").resources().account is None
    _, findings = budget_warnings(res, ws_ctx.config.compute, "slurm")
    assert "billed to account project_b" in findings[0].message
    _, findings = budget_warnings(StageRunParams(stage="x").resources(),
                                  ws_ctx.config.compute, "slurm")
    assert "billed to" not in findings[0].message




# (the mock's fault, what the scheduler's or engine's word on the end says, the engine's
# own line in the log tail): a crash is not classified, its words come back for the reader.
# A job the scheduler kills is told by the one fact that decides the next step: how far it
# got, and that it can continue.
CRASHES = [
    ("lincs", [], "LINCS WARNING"),
    ("walltime", ["killed at its walltime", "10995 of 50000", "continue_run"], None),
]


@pytest.mark.parametrize("mode,says,words", CRASHES)
def test_a_failed_run_returns_its_log_for_the_reader(ws_ctx, monkeypatch, mode, says, words):
    from tests.conftest import NVT_STAGE, approved_study

    ws = ws_ctx.workspace
    prep = REGISTRY.call("gmx_pdb2gmx", ws_ctx, {"structure": _write_pdb(ws),
                                                 "forcefield": "amber99sb-ildn",
                                                 "water": "tip3p"})
    approved_study(ws_ctx, next(a.path for a in prep.artifacts if a.role == "structure"),
                   next(a.path for a in prep.artifacts if a.role == "topology"), [NVT_STAGE])
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"}).ok
    monkeypatch.setenv("MOCK_GMX_FAIL", mode)
    submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"})
    results = _wait_for_job(ws_ctx, submitted.job_id)
    assert results.state == "FAILED" and not results.ok
    assert (results.diagnosis is None) is not bool(says)
    for phrase in says:
        assert phrase in results.diagnosis
    if words:
        assert words in results.log_tail


@pytest.mark.parametrize("grompp_fails", [False, True])
def test_a_restrained_run_input_holds_atoms_at_its_structure(ws_ctx, monkeypatch, grompp_fails):
    """`-DPOSRES*` with no reference given: grompp is given the structure as `-r`, the usual
    choice, and says so rather than refusing; when grompp fails, the note is never named among
    grompp's own warnings."""
    from myrmidon.engines.gromacs.run import grompp

    ws = ws_ctx.workspace
    run_stage = ws.stage("run")
    (run_stage / "nvt.mdp").write_text(GOOD_MDP + "define = -DPOSRES\n")
    prep = REGISTRY.call("gmx_pdb2gmx", ws_ctx, {"structure": _write_pdb(ws),
                                                 "forcefield": "amber99sb-ildn",
                                                 "water": "tip3p"})
    structure = next(a.path for a in prep.artifacts if a.role == "structure")
    topology = next(a.path for a in prep.artifacts if a.role == "topology")
    if grompp_fails:
        monkeypatch.setenv("MOCK_GMX_FAIL", "grompp")
    tpr = grompp(ws_ctx, run_stage / "nvt.mdp", ws.resolve(structure), ws.resolve(topology), None,
                 None, run_stage / "nvt.tpr", run_stage)
    assert tpr.ok is not grompp_fails, tpr.summary
    assert "REFERENCE" not in tpr.summary
    assert tpr.command[tpr.command.index("-r") + 1].endswith(structure)
    (note,) = [w for w in tpr.findings if w.id == "GROMPP_RESTRAINT_REFERENCE_DEFAULTED"]
    assert note.severity == "info"


GMX_FIXTURES = __import__("pathlib").Path(__file__).parents[1] / "fixtures" / "gromacs"


@pytest.mark.parametrize(("output", "skipped"), [
    ("make_ndx_commands", ["r XYZ", "foo bar"]),
    ("make_ndx_missing_group", ["1 | 40", "del 40"]),
])
def test_commands_make_ndx_skipped_are_read_from_its_output(output, skipped):
    from myrmidon.engines.gromacs.index import rejected_ndx_commands

    sent = (GMX_FIXTURES / f"{output}.in").read_text().splitlines()[:-1]
    real = (GMX_FIXTURES / f"{output}.out").read_text()
    assert [c for c, _ in rejected_ndx_commands(real, sent)] == skipped


# (commands, what make_ndx is sent): a quoted name that several default groups share for
# one set of atoms (a ligand's residue and its molecule) is the first one's number; a name
# whose groups differ, or that one group holds, is sent as written, and so is every command
# after one that renumbers or renames groups
DEFAULT_GROUPS = [("System", [1, 2, 3, 4]), ("Protein", [1, 2]), ("LIG", [3]),
                  ("Other", [3, 4]), ("LIG", [3]), ("CL", [4]), ("CL", [4, 5])]
QUOTED = [
    (['"Protein" | "LIG"'], ['"Protein" | 2']),
    (['"Protein" | "lig"'], ['"Protein" | 2']),  # GROMACS matches a name whatever its case
    (['"CL"'], ['"CL"']),
    (['"Other"', "name 7 Lig"], ['"Other"', "name 7 Lig"]),
    (['"LIG"', "del 0", '"LIG"'], ["2", "del 0", '"LIG"']),
]


@pytest.mark.parametrize(("commands", "sent"), QUOTED)
def test_a_name_default_groups_repeat_for_one_set_of_atoms_is_resolved(commands, sent):
    from myrmidon.engines.gromacs.index import resolve_repeated_names

    out, said = resolve_repeated_names(commands, DEFAULT_GROUPS)
    assert out == sent and bool(said) is (out != commands)


def _moltype(name, n):
    rows = "".join(f"{i} X 1 {name} A{i} {i} 0.0 1.0\n" for i in range(1, n + 1))
    return f"[ moleculetype ]\n{name} 3\n[ atoms ]\n{rows}\n"


#: the trimmed systems' topologies: a protein first, and an anion first with its ion last
TOPOLOGIES = {
    "trpcage_water.gro": _moltype("Protein_chain_A", 304) + _moltype("SOL", 3)
    + "[ system ]\nx\n[ molecules ]\nProtein_chain_A 1\nSOL 10\n",
    "acetate_water.gro": _moltype("OAC", 7) + _moltype("SOL", 3) + _moltype("NA", 1)
    + "[ system ]\nx\n[ molecules ]\nOAC 1\nSOL 20\nNA 1\n",
    "unreadable": '#include "elsewhere.itp"\n' + _moltype("SOL", 3)
    + "[ system ]\nx\n[ molecules ]\nProtein_chain_A 1\nSOL 10\n",
    "water_unreadable": _moltype("Protein_chain_A", 304) + '#include "elsewhere.itp"\n'
    + "[ system ]\nx\n[ molecules ]\nProtein_chain_A 1\nSOL 10\n",
}

# (structure, topology, group, the finding it is refused or warned on, the moleculetype
# reported). Restraints are numbered within their molecule: from 1 only for the first one.
GENRESTR = [
    ("trpcage_water.gro", "trpcage_water.gro", "Protein", None, "Protein_chain_A"),
    ("trpcage_water.gro", "trpcage_water.gro", "C-alpha", None, "Protein_chain_A"),
    ("acetate_water.gro", "acetate_water.gro", "OAC", None, "OAC"),
    ("acetate_water.gro", "acetate_water.gro", "NA", "GENRESTR_NOT_MOLECULE_NUMBERING", "NA"),
    ("acetate_water.gro", "acetate_water.gro", "non-Water", "GENRESTR_SPANS_MOLECULES", None),
    ("trpcage_water.gro", "trpcage_water.gro", "SOL", "GENRESTR_SPANS_MOLECULES", None),
    ("trpcage_water.gro", "unreadable", "SOL", "GENRESTR_LAYOUT_UNKNOWN", None),
    ("trpcage_water.gro", "water_unreadable", "Protein", None, "Protein_chain_A"),
]


@pytest.mark.parametrize(("structure", "topology", "group", "finding", "molecule"), GENRESTR)
def test_restraints_are_numbered_from_their_molecule(
        ws_ctx, structure, topology, group, finding, molecule):
    ws = ws_ctx.workspace
    stage = ws.stage("input")
    (stage / "conf.gro").write_text((GMX_FIXTURES / structure).read_text())
    (stage / "topol.top").write_text(TOPOLOGIES[topology])
    obs = REGISTRY.call("gmx_genrestr", ws_ctx, {
        "structure": ws.relpath(stage / "conf.gro"), "topology": ws.relpath(stage / "topol.top"),
        "group": group, "force_constants": [1000, 1000, 1000]})
    found = {w.id for w in obs.findings}
    assert (finding in found) if finding else not found, obs.summary
    assert obs.ok is (finding in (None, "GENRESTR_LAYOUT_UNKNOWN"))
    assert obs.molecule == molecule


def test_a_group_genrestr_does_not_have_comes_back_with_the_ones_it_has(ws_ctx):
    ws = ws_ctx.workspace
    stage = ws.stage("input")
    (stage / "conf.gro").write_text((GMX_FIXTURES / "acetate_water.gro").read_text())
    (stage / "topol.top").write_text(TOPOLOGIES["acetate_water.gro"])
    obs = REGISTRY.call("gmx_genrestr", ws_ctx, {
        "structure": ws.relpath(stage / "conf.gro"), "topology": ws.relpath(stage / "topol.top"),
        "group": "LIG", "force_constants": [1000, 1000, 1000]})
    assert not obs.ok
    assert "OAC" in {g.name for g in obs.available_groups}


LIGAND_FIXTURES = GMX_FIXTURES.parent / "ligand"

# (selection parameters, the finding it is refused on, fields of the selection). A
# deposited excerpt: three residues of chain A, nine atoms with a B location, the ligand,
# two phosphates, a buffer molecule, three crystal waters.
SELECTIONS = [
    ({"chains": ["A"], "ligand": "JZ4"}, None,
     {"protein_atoms": 23, "protein_residues": 3, "ligand_atoms": 10, "ligand_hydrogens": 0,
      "discarded": {"PO4": 2, "BME": 1, "HOH": 3}, "altloc": "A", "altloc_atoms": 9}),
    # kept heteroatoms leave the polymer's chain: pdb2gmx refuses a chain of mixed types
    ({"chains": ["A"], "ligand": None, "keep": ["HOH"]}, None,
     {"protein_atoms": 26, "ligand": None, "kept_hetero": {"HOH": 3}, "kept_chains": {"HOH": "B"},
      "discarded": {"JZ4": 1, "PO4": 2, "BME": 1}}),
    ({"chains": ["A"], "ligand": "JZ4", "altloc": "B"}, None, {"protein_atoms": 23}),
    ({"chains": ["B"], "ligand": "JZ4"}, "STRUCTURE_CHAIN_NOT_FOUND", {}),
    ({"chains": ["A"], "ligand": "ATP"}, "STRUCTURE_LIGAND_NOT_FOUND", {}),
    ({"chains": ["A"], "ligand": "PO4"}, "STRUCTURE_LIGAND_AMBIGUOUS", {}),
    ({"chains": ["A"], "ligand": "PO4", "ligand_resid": 166}, None, {"ligand_atoms": 5}),
    ({"chains": ["A"], "ligand": "JZ4", "altloc": "C"}, "STRUCTURE_ALTLOC_MISSING", {}),
]


@pytest.mark.parametrize(("params", "finding", "fields"), SELECTIONS)
def test_a_deposited_structure_splits_into_protein_ligand_and_discard(
        ws_ctx, params, finding, fields):
    ws = ws_ctx.workspace
    pdb = ws.stage("fetch") / "3htb.pdb"
    pdb.write_text((LIGAND_FIXTURES / "3htb_excerpt.pdb").read_text())
    obs = REGISTRY.call("structure_select", ws_ctx, {"structure": ws.relpath(pdb), **params})
    assert obs.ok is (finding is None), obs.summary
    assert finding is None or finding in {w.id for w in obs.findings}
    for key, value in fields.items():
        assert getattr(obs, key) == value, key
    if obs.ok:
        lines = (ws.root / obs.artifacts[0].path).read_text().splitlines()
        assert sum(ln.startswith(("ATOM", "HETATM")) for ln in lines) == obs.protein_atoms
        assert all(ln[16] == " " for ln in lines if ln.startswith("ATOM"))
        hetero = [ln for ln in lines if ln.startswith("HETATM")]
        if hetero:  # after the polymer's TER, under chain ids of their own, numbered from 1
            assert lines[lines.index(hetero[0]) - 1] == "TER"
            assert {ln[21] for ln in hetero} == set(obs.kept_chains.values())
            assert not set(obs.kept_chains.values()) & set(obs.chains)
            for name, n in obs.kept_hetero.items():
                numbers = [int(ln[22:26]) for ln in hetero if ln[17:20].strip() == name]
                assert sorted(set(numbers)) == list(range(1, n + 1))


@pytest.mark.parametrize(("build", "built", "missing"), [
    (True, {"A:THR21": ["CG2", "OG1"]}, {}),
    (False, {}, {"A:THR21": ["OG1", "CG2"]}),
])
def test_a_residue_the_deposit_leaves_incomplete_is_built_or_named(
        ws_ctx, build, built, missing):
    """pdb2gmx refuses a residue without its heavy atoms: they are built and listed, or the
    deposit's own REMARK 470 names them."""
    if build:
        pytest.importorskip("pdbfixer")
    ws = ws_ctx.workspace
    pdb = ws.stage("fetch") / "3htb.pdb"
    lines = (LIGAND_FIXTURES / "3htb_excerpt.pdb").read_text().splitlines()
    pdb.write_text("\n".join(["REMARK 470     THR A  21    OG1  CG2", *(
        ln for ln in lines if not (ln[17:26] == "THR A  21" and ln[12:16].strip() in
                                   ("OG1", "CG2")))]) + "\n")
    obs = REGISTRY.call("structure_select", ws_ctx, {
        "structure": ws.relpath(pdb), "chains": ["A"], "ligand": "JZ4",
        "build_missing_atoms": build})
    assert obs.ok, obs.summary
    assert {k: sorted(v) for k, v in obs.built_atoms.items()} == built
    assert obs.missing_atoms == missing
    assert obs.protein_atoms == 21 + 2 * build
    assert {"STRUCTURE_ATOMS_BUILT" if build else "STRUCTURE_ATOMS_MISSING"} <= {
        w.id for w in obs.findings}


#: a protein topology laid out as pdb2gmx writes one: force field, molecule, water, ions
PROTEIN_TOP = """\
#include "amber99sb-ildn.ff/forcefield.itp"

[ moleculetype ]
Protein_chain_A     3

[ atoms ]
     1         N3      1    MET      N      1     0.1592      14.01
     2         CT      1    MET     CA      2     0.0221      12.01
     3          C      1    MET      C      3     0.8187      12.01

#ifdef POSRES
#include "posre.itp"
#endif

; Include water topology
#include "amber99sb-ildn.ff/tip3p.itp"

; Include topology for ions
#include "amber99sb-ildn.ff/ions.itp"

[ system ]
Protein

[ molecules ]
; Compound        #mols
Protein_chain_A     1
"""
PROTEIN_GRO = ("protein\n    3\n    1MET      N    1   2.000   2.000   2.000\n"
               "    1MET     CA    2   2.100   2.000   2.000\n"
               "    1MET      C    3   2.200   2.000   2.000\n   4.00000   4.00000   4.00000\n")

# (the ligand's .itp, coordinates and restraints, the finding the assembly is refused on).
# The itp is a real acpype run's on the deposited ligand with hydrogens added.
ASSEMBLIES = [
    ("real", "real", range(1, 11), None),
    ("acpype_top", "real", range(1, 11), "COMPLEX_LIGAND_DEFAULTS"),
    ("real", "real", range(1, 31), "COMPLEX_RESTRAINTS_OUT_OF_RANGE"),
    ("real", "reordered", range(1, 11), "COMPLEX_LIGAND_ATOM_ORDER"),
    ("real", "real", None, None),
    ("listed", "real", range(1, 11), None),  # the same ligand as the list's one component
]


@pytest.mark.parametrize(("itp", "coords", "restrained", "finding"), ASSEMBLIES)
def test_a_ligand_is_parametrised_and_placed_where_grompp_reads_it(
        ws_ctx, itp, coords, restrained, finding):
    ws = ws_ctx.workspace
    pdb = ws.stage("fetch") / "3htb.pdb"
    pdb.write_text((LIGAND_FIXTURES / "3htb_excerpt.pdb").read_text())
    sel = REGISTRY.call("structure_select", ws_ctx, {"structure": ws.relpath(pdb),
                                                     "chains": ["A"], "ligand": "JZ4"})
    ligand = sel.artifacts[1].path
    refused = REGISTRY.call("ligand_parametrize", ws_ctx, {
        "structure": ligand, "net_charge": 0, "hydrogens": "present", "atom_types": "gaff2",
        "charge_method": "bcc"})
    assert [w.id for w in blocking(refused)] == ["LIGAND_HYDROGENS_ABSENT"]
    par = REGISTRY.call("ligand_parametrize", ws_ctx, {
        "structure": ligand, "net_charge": 0, "hydrogens": "add_by_valence",
        "atom_types": "gaff2", "charge_method": "bcc"})
    assert par.ok, par.summary
    assert (par.molecule, par.net_charge, par.charge_method) == ("JZ4", 0.0, "AM1-BCC (sqm)")
    assert par.n_atoms == 10 + par.hydrogens_added
    # acpype's restraints, checked: the ten heavy atoms, numbered within the molecule
    assert {a.role for a in par.artifacts} == {"structure", "itp", "topology",
                                               "position_restraints"}
    assert (par.restrained_atoms, par.restraints_define) == (10, "POSRES_JZ4")
    radical = REGISTRY.call("ligand_parametrize", ws_ctx, {
        "structure": ligand, "net_charge": 1, "hydrogens": "add_by_valence",
        "atom_types": "gaff2", "charge_method": "bcc"})
    assert [w.id for w in blocking(radical)] == ["LIGAND_ODD_ELECTRONS"]
    made = {a.role: ws.root / a.path for a in par.artifacts}

    stage = ws.stage("input")
    (stage / "protein.top").write_text(PROTEIN_TOP)
    (stage / "posre.itp").write_text("[ position_restraints ]\n1 1 1000 1000 1000\n")
    (stage / "protein.gro").write_text(PROTEIN_GRO)
    real_itp = (LIGAND_FIXTURES / "jz4_gaff2_bcc.itp").read_text()
    (stage / "lig.itp").write_text(made["topology"].read_text() if itp == "acpype_top"
                                   else real_itp)
    names = [a["name"] for a in parse_itp_atoms(real_itp)["JZ4"]]
    if coords == "reordered":
        names = names[1:] + names[:1]
    real_gro = "".join(f"    1  JZ4{name:>5}{i:5d}   2.000   2.000   2.000\n"
                       for i, name in enumerate(names, start=1))
    (stage / "lig.gro").write_text(f"JZ4\n   22\n{real_gro}   3.0 3.0 3.0\n")
    params = {"structure": ws.relpath(stage / "protein.gro"),
              "topology": ws.relpath(stage / "protein.top"),
              "ligand_structure": ws.relpath(stage / "lig.gro"),
              "ligand_itp": ws.relpath(stage / "lig.itp"), "ligand_restraints": None}
    if restrained is not None:
        (stage / "posre_lig.itp").write_text("[ position_restraints ]\n" + "".join(
            f"{i} 1 1000 1000 1000\n" for i in restrained))
        params["ligand_restraints"] = ws.relpath(stage / "posre_lig.itp")
    if itp == "listed":
        params["ligands"] = [{"structure": params.pop("ligand_structure"),
                              "itp": params.pop("ligand_itp"),
                              "restraints": params.pop("ligand_restraints"),
                              "restraints_define": "POSRES_LIG"}]
    obs = REGISTRY.call("complex_assemble", ws_ctx, params)
    assert obs.ok is (finding is None), obs.summary
    if finding:
        assert finding in {w.id for w in obs.findings}
        return
    assert (obs.n_atoms, obs.ligand_atoms, obs.molecule) == (25, 22, "JZ4")
    assert obs.net_charge == 1.0
    assert obs.restrained_atoms == (10 if restrained else 0)
    top = (ws.root / next(a.path for a in obs.artifacts if a.role == "topology")).read_text()
    lines = [ln.strip() for ln in top.splitlines()]
    assert lines.index('#include "complex_atomtypes.itp"') < lines.index("[ moleculetype ]")
    assert lines.index("[ moleculetype ]") < lines.index('#include "JZ4.itp"') \
        < lines.index('#include "amber99sb-ildn.ff/tip3p.itp"')
    assert ("#ifdef POSRES_LIG" in lines) is bool(restrained)
    assert [ln.split() for ln in lines[-2:]] == [["Protein_chain_A", "1"], ["JZ4", "1"]]
    gro = (ws.root / next(a.path for a in obs.artifacts if a.role == "structure"))
    assert gro.read_text().splitlines()[-2][5:15].split() == ["JZ4", "H11"]
    assert sel.residue_map == {1: "A:MET1", 2: "A:ASN2", 3: "A:THR21"}
    # the facts the agent reasons over: a ligand with no hydrogens, a renumbered topology
    assert (sel.system_profile["ligand_hydrogens"], sel.system_profile["has_residue_offset"]) \
        == (0, True)
    assert obs.system_profile["ligand_atoms"] == 22


# (a real pdb2gmx's output, what it decided without being asked)
DECISIONS = [
    ("pdb2gmx_1hel.out", {"tautomers": ["A:HIS15: HISD"],
                          "termini": ["A:LYS1: start", "A:LEU129: end"],
                          "disulfides": ["CYS6-CYS127", "CYS30-CYS115", "CYS64-CYS80",
                                         "CYS76-CYS94"]}),
    ("pdb2gmx_1l2y.out", {"tautomers": [], "termini": [], "disulfides": []}),
]


@pytest.mark.parametrize(("output", "decided"), DECISIONS)
def test_what_pdb2gmx_decides_by_itself_is_read_from_its_output(output, decided):
    from myrmidon.engines.gromacs.prep import pdb2gmx_decisions

    assert pdb2gmx_decisions((GMX_FIXTURES / output).read_text()) == decided


def _selected(ws_ctx, keep=()):
    """The 3htb excerpt selected (chain A, JZ4, ``keep``) and its ligand parametrised:
    (the polymer's .pdb, the ligand as system_build takes it)."""
    ws = ws_ctx.workspace
    pdb = ws.stage("fetch") / "3htb.pdb"
    pdb.write_text((LIGAND_FIXTURES / "3htb_excerpt.pdb").read_text())
    sel = REGISTRY.call("structure_select", ws_ctx, {"structure": ws.relpath(pdb),
                                                     "chains": ["A"], "ligand": "JZ4",
                                                     "keep": list(keep)})
    par = REGISTRY.call("ligand_parametrize", ws_ctx, {
        "structure": sel.artifacts[1].path, "net_charge": 0, "hydrogens": "add_by_valence",
        "atom_types": "gaff2", "charge_method": "bcc"})
    made = {a.role: a.path for a in par.artifacts}
    return sel.artifacts[0].path, {"structure": made["structure"], "itp": made["itp"],
                                   "restraints": made["position_restraints"]}


SOLVATED = {"forcefield": "amber99sb-ildn", "water": "tip3p", "box_type": "cubic",
            "distance_nm": 1.0}
# (what is built, the steps it completes, the finding it stops on). The excerpt's polymer
# is neutral, so ions come only with salt; crystal waters kept beside a ligand stay apart
# from the bulk water ions replace; a second chain's charge is the system's too; a system
# already solvated takes no second shell, and one brought charged is neutralised.
BUILDS = [
    ("apo", {}, ["pdb2gmx", "editconf", "solvate", "index"], None),
    ("apo", {"concentration_mol_l": 0.15},
     ["pdb2gmx", "editconf", "solvate", "genion", "index"], None),
    ("complex", {}, ["pdb2gmx", "components", "editconf", "solvate", "index"], None),
    ("pocket waters", {}, ["pdb2gmx", "editconf", "solvate", "index"], None),
    ("small molecule", {}, ["components", "editconf", "solvate", "index"], None),
    ("small molecule", {"water": "none", "solvate": False}, ["components", "editconf", "index"],
     None),
    ("holo", {"concentration_mol_l": 0.15},
     ["pdb2gmx", "components", "editconf", "solvate", "genion", "index"], None),
    ("two chains", {}, ["pdb2gmx", "editconf", "solvate", "genion", "index"], None),
    ("presolvated", {"solvate": False}, ["genion", "index"], None),
    ("dry topology", {"water": "tip3p", "box_type": "cubic", "distance_nm": 1.0},
     ["editconf", "solvate", "index"], None),
    ("presolvated", {"water": "tip3p"}, [], "SOLVATE_ALREADY_SOLVATED"),
    ("apo", {"forcefield": "charmm27", "concentration_mol_l": 0.15},
     ["pdb2gmx", "editconf", "solvate"], "BUILD_IONS_UNRESOLVED"),
    ("genion fails", {"concentration_mol_l": 0.15}, ["pdb2gmx", "editconf", "solvate"], None),
]


@pytest.mark.parametrize(("system", "params", "steps", "finding"), BUILDS)
def test_a_system_is_built_in_one_call_and_a_failed_step_leaves_the_ones_before(
        ws_ctx, monkeypatch, system, params, steps, finding):
    ws = ws_ctx.workspace
    protein, ligand = _selected(ws_ctx, ["HOH"] if system in ("pocket waters", "holo") else ())
    call = {"structure": protein, **SOLVATED}
    if system in ("complex", "holo"):
        call["ligands"] = [ligand]
    elif system in ("two chains", "presolvated"):  # a neutral chain A, and chain B of +2
        lines = [ln for ln in ws.resolve(protein).read_text().splitlines()
                 if ln.startswith("ATOM")]
        lines += ["TER"] + [ln[:21] + "B" + ln[22:] for ln in (
            STRUCTURES / "1hel_excerpt.pdb").read_text().splitlines() if ln.startswith("ATOM")]
        two = ws.stage("input") / "two.pdb"
        two.write_text("\n".join([*lines, "END"]) + "\n")
        call["structure"] = ws.relpath(two)
    elif system == "small molecule":
        call = {**SOLVATED, "ligands": [ligand]}
    if system == "presolvated":  # solvated, its charge left for this build
        first = REGISTRY.call("system_build", ws_ctx, {**call, "neutralize": False})
        call = {"structure": first.structure, "topology": first.topology}
    elif system == "dry topology":  # a topology brought without its water model
        prep = REGISTRY.call("gmx_pdb2gmx", ws_ctx, {"structure": protein, **{
            k: SOLVATED[k] for k in ("forcefield", "water")}})
        made = {a.role: ws.resolve(a.path) for a in prep.artifacts}
        made["topology"].write_text("".join(
            ln for ln in made["topology"].read_text().splitlines(keepends=True)
            if "tip3p.itp" not in ln))
        call = {"structure": ws.relpath(made["structure"]),
                "topology": ws.relpath(made["topology"])}
    elif system == "genion fails":
        monkeypatch.setenv("MOCK_GMX_FAIL", "genion")
    obs = REGISTRY.call("system_build", ws_ctx, {**call, **params})
    assert obs.ok is (finding is None and system != "genion fails"), obs.summary
    assert obs.completed_steps == steps
    assert finding is None or finding in {f.id for f in obs.findings}
    if system == "genion fails":  # gmx_genion finishes from the last good files
        monkeypatch.delenv("MOCK_GMX_FAIL")
        made = {a.role: a.path for a in obs.artifacts if "solvated" in a.path}
        rest = REGISTRY.call("gmx_genion", ws_ctx, {**made, "concentration_mol_l": 0.15})
        assert rest.ok, rest.summary
    if not obs.ok:
        return
    assert [a.role for a in obs.artifacts[:3]] == ["structure", "topology", "index"]
    # the built system's manifest: every atom in a component, the structure's atoms the
    # topology's, the deposit's residues where the polymer is the one selected, crystal
    # waters a population apart from the bulk, each restraint switch with what it holds
    manifest = obs.manifest
    assert (manifest["status"], manifest["correspondence"]["structure"]) == (
        "resolved", "verified")
    assert sum(c["atoms"] for c in manifest["components"]) == obs.n_atoms
    assert manifest["correspondence"]["deposit"] == (
        "absent" if system == "small molecule" else "unresolved" if system in (
            "two chains", "presolvated") else "verified")
    waters = [c for c in manifest["components"] if c["kind"] == "solvent"]
    assert len(waters) == (2 if system in ("pocket waters", "holo") else 1 if waters else 0)
    if system in ("complex", "holo", "small molecule"):
        assert manifest["groups"]["ligand"] == ["JZ4#1"]
        assert manifest["coverage"]["gromacs:define:POSRES_JZ4"]["atoms"] == {"JZ4": 10}
    groups = dict(ndx_groups(ws.resolve(obs.index).read_text()))
    top = ws.resolve(obs.topology).read_text()
    if "solvate" in steps or system == "presolvated":
        assert len(groups["Water_and_ions"]) + len(groups["Solute"]) == obs.n_atoms
    else:
        assert "Water_and_ions" not in groups and "SOL" not in top
    assert ("JZ4#1" in manifest["groups"].get("ligand", [])) is (
        system in ("complex", "small molecule", "holo"))
    if system == "two chains":
        assert obs.n_ions_negative == 2
    if system == "dry topology":
        assert '#include "amber99sb-ildn.ff/tip3p.itp"' in top
    if system == "complex":
        assert "-DPOSRES_JZ4" in obs.system_profile["restraint_defines"]
        assert obs.convention_unchecked == []
    if "genion" in steps:
        assert (obs.positive_ion, obs.negative_ion) == ("NA", "CL")


STRUCTURES = GMX_FIXTURES.parent / "structure"


def test_an_entry_fetched_as_mmcif_selects_to_the_atoms_its_pdb_file_holds(ws_ctx, monkeypatch):
    """The same deposit as mmCIF (fetched, chain id AB) and as PDB (chain A): the selection
    writes the same atoms, the mmCIF chain one character wide, its deposited label kept."""
    import httpx

    class Entry:
        content = (STRUCTURES / "3htb_excerpt.cif").read_bytes()

        def raise_for_status(self):
            return None

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Entry() if url.endswith("/3htb.cif")
                        else (_ for _ in ()).throw(httpx.ConnectError(url)))
    ws = ws_ctx.workspace
    fetched = REGISTRY.call("fetch_pdb", ws_ctx, {"pdb_id": "3HTB"})
    assert fetched.ok, fetched.summary
    assert fetched.chains == ["AB"] and fetched.het_residues == ["BME", "JZ4", "PO4"]
    assert (fetched.system_profile["experimental_ph"],
            fetched.system_profile["resolution_a"]) == (6.5, 1.81)
    pdb = ws.stage("input") / "3htb.pdb"
    pdb.write_text((LIGAND_FIXTURES / "3htb_excerpt.pdb").read_text())
    written = []
    for path, chain in ((fetched.artifacts[0].path, "AB"), (ws.relpath(pdb), "A")):
        sel = REGISTRY.call("structure_select", ws_ctx, {
            "structure": path, "chains": [chain], "ligand": "JZ4", "keep": ["HOH"]})
        assert sel.ok, sel.summary
        written.append([[ln for ln in ws.resolve(a.path).read_text().splitlines()
                         if ln.startswith(("ATOM", "HETATM"))] for a in sel.artifacts])
        assert sel.residue_map[1] == f"{chain}:MET1"
        assert sel.chain_ids == ({"AB": "A"} if chain == "AB" else {})
    assert written[0] == written[1]


#: a zinc two angstroms off His15's NE2, as a deposit would hold a coordinated metal
ZINC = "HETATM 1002 ZN    ZN A 201    {:8.3f}{:8.3f}{:8.3f}  1.00 20.00          ZN"

# (the residue identities changed, what pdb2gmx decides of the histidine, the chloride
# ions the charge it reports takes, the finding the selection stops on): a protonation
# state is a rename pdb2gmx keeps, another residue a side chain built on the backbone
MUTATIONS = [
    ([], ["A:HIS15: HISD"], 2, None),
    (["A:HIS15->HIP"], [], 3, None),
    (["A:LEU17->ALA"], ["A:HIS15: HISD"], 2, None),
    (["A:LEU16->ALA"], None, None, "STRUCTURE_MUTATION_TARGET_NOT_FOUND"),
]


@pytest.mark.parametrize(("mutations", "tautomers", "chlorides", "finding"), MUTATIONS)
def test_a_residue_is_mutated_or_protonated_by_its_name(ws_ctx, mutations, tautomers,
                                                        chlorides, finding):
    pytest.importorskip("pdbfixer")
    ws = ws_ctx.workspace
    text = (STRUCTURES / "1hel_excerpt.pdb").read_text()
    ne2 = next(ln for ln in text.splitlines() if ln[17:26] == "HIS A  15" and " NE2" in ln)
    x, y, z = (float(ne2[i:i + 8]) for i in (30, 38, 46))
    pdb = ws.stage("fetch") / "1hel.pdb"
    pdb.write_text(text.replace("END", ZINC.format(x + 2.1, y, z) + "\nEND"))
    sel = REGISTRY.call("structure_select", ws_ctx, {"structure": ws.relpath(pdb),
                                                     "chains": ["A"], "mutations": mutations})
    assert sel.ok is (finding is None), sel.summary
    if finding:
        assert [f.id for f in sel.findings] == [finding]
        return
    profile = sel.system_profile
    assert profile["metal_shells"] == ["A:ZN201: A:HIS15 NE2 2.10"]
    assert profile.get("mutated_residues", []) == sel.mutated and len(sel.mutated) == len(
        mutations)
    atoms = [ln for ln in ws.resolve(sel.artifacts[0].path).read_text().splitlines()
             if ln.startswith("ATOM")]
    leu17 = {ln[12:16].strip() for ln in atoms if ln[22:26] == "  17"}
    assert leu17 == ({"N", "CA", "C", "O", "CB"} if "A:LEU17->ALA" in mutations
                     else {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"})
    assert ("STRUCTURE_RESIDUES_MUTATED" in {f.id for f in sel.findings}) is (
        "A:LEU17->ALA" in mutations)
    built = REGISTRY.call("system_build", ws_ctx, {**SOLVATED, "structure": sel.artifacts[0].path})
    assert built.ok, built.summary
    assert built.system_profile.get("tautomers", []) == tautomers
    assert built.system_profile["termini"] == ["A:LYS1: start", "A:TYR20: end"]
    assert built.n_ions_negative == chlorides


#: the dictionary's entries a selection looks up: JZ4 and BME as the CCD states them
CCD = {"JZ4": ("2-propylphenol", "C9 H12 O"), "BME": ("BETA-MERCAPTOETHANOL", "C2 H6 O S")}
#: a zinc centre built outside, as system_build takes one
ZINC_ITP = ("[ atomtypes ]\nZn2 30 65.38 0.0 A 1.95998e-01 1.04600e-01\n\n[ moleculetype ]\n"
            "ZNC 1\n\n[ atoms ]\n1 Zn2 1 ZNC ZN 1 2.0 65.38\n")
ZINC_GRO = "zinc\n    1\n    1ZNC     ZN    1   1.500   1.500   1.500\n   3.0 3.0 3.0\n"

# (what the components are, the call that stops on it and the finding it stops on): two
# species each from its own copy, held to the dictionary and placed in one topology with
# their atom types once; a molecule the deposit resolves in part, a protonation the formula
# does not have, a type redefined, a convention not the force field's; a metal centre is
# not GAFF's, and comes in built outside
COMPONENTS = [
    ("two species", None, None),
    ("partially resolved", "ligand_parametrize", "LIGAND_FORMULA_DIFFERS_FROM_CCD"),
    ("phenolate", "ligand_parametrize", "LIGAND_FORMULA_DIFFERS_FROM_CCD"),
    ("type redefined", "system_build", "COMPLEX_ATOMTYPE_CONFLICT"),
    ("other convention", "system_build", "COMPLEX_DEFAULTS_MISMATCH"),
    ("zinc centre", "ligand_parametrize", "LIGAND_OUTSIDE_GAFF"),
]


@pytest.mark.parametrize(("case", "stops", "finding"), COMPONENTS)
def test_components_are_selected_held_to_the_dictionary_and_placed_together(
        ws_ctx, monkeypatch, case, stops, finding):
    import httpx

    entries = dict(CCD)
    if case == "partially resolved":  # the dictionary's molecule has a carbon more
        entries["JZ4"] = ("2-butylphenol", "C10 H14 O")

    class Answer:
        status_code = 200

        def __init__(self, code):
            name, formula = entries[code]
            self.data = {"chem_comp": {"id": code, "name": name, "formula": formula,
                                       "pdbx_formal_charge": 0},
                         "rcsb_chem_comp_descriptor": {"SMILES": "C"}}

        def raise_for_status(self):
            return None

        def json(self):
            return self.data

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Answer(url.rsplit("/", 1)[-1]))
    ws = ws_ctx.workspace
    pdb = ws.stage("fetch") / "3htb.pdb"
    pdb.write_text((LIGAND_FIXTURES / "3htb_excerpt.pdb").read_text())
    sel = REGISTRY.call("structure_select", ws_ctx, {"structure": ws.relpath(pdb),
                                                     "chains": ["A"], "ligands": ["JZ4", "BME"]})
    assert sel.ok, sel.summary
    assert [lig["file"] for lig in sel.ligands] == ["JZ4_A167.pdb", "BME_A168.pdb"]
    assert [lig["ccd"]["formula"] for lig in sel.ligands] == [
        entries["JZ4"][1], entries["BME"][1]]
    assert ("STRUCTURE_LIGAND_ATOMS_MISSING" in {f.id for f in sel.findings}) is (
        case == "partially resolved")
    assert len(sel.system_profile["ligands"]) == 2
    copies = {lig["resname"]: art.path for lig, art in zip(sel.ligands, sel.artifacts[1:],
                                                           strict=True)}
    if case == "zinc centre":
        zinc = ws.stage("input") / "zinc.pdb"
        zinc.write_text(pdb_atom_line(1, "ZN", "ZNC", "A", 1, "", (15.0, 15.0, 15.0), "ZN")
                        .replace("ATOM  ", "HETATM") + "\nEND\n")
        copies["ZNC"] = ws.relpath(zinc)
    refused = {"partially resolved": "JZ4", "phenolate": "JZ4", "zinc centre": "ZNC"}.get(case)
    made = {}
    for name, path in copies.items():
        par = REGISTRY.call("ligand_parametrize", ws_ctx, {
            "structure": path, "net_charge": -1 if case == "phenolate" and name == "JZ4" else 0,
            "hydrogens": "add_by_valence", "atom_types": "gaff2", "charge_method": "bcc"})
        if name == refused:
            assert finding in {f.id for f in par.findings}, par.summary
            continue
        assert par.ok, par.summary
        made[name] = {a.role: a.path for a in par.artifacts}
    ligands = [{"structure": m["structure"], "itp": m["itp"],
                "restraints": m["position_restraints"]} for m in made.values()]
    if case == "zinc centre":  # the centre built outside: its molecule and coordinates
        (ws.stage("input") / "zinc.itp").write_text(ZINC_ITP)
        (ws.stage("input") / "zinc.gro").write_text(ZINC_GRO)
        ligands.append({"structure": ws.relpath(ws.stage("input") / "zinc.gro"),
                        "itp": ws.relpath(ws.stage("input") / "zinc.itp")})
    if case == "type redefined":  # BME's c3 with JZ4's name and other numbers
        itp = ws.resolve(made["BME"]["itp"])
        itp.write_text(itp.read_text().replace("3.39771e-01", "3.50000e-01"))
    if case == "other convention":  # BME parametrised for a 1-4 scaling of 1
        top = ws.resolve(made["BME"]["itp"]).with_suffix(".top")
        top.write_text(top.read_text().replace("0.5     0.8333333333", "1.0     1.0"))
    if stops == "ligand_parametrize" and case != "zinc centre":
        return
    built = REGISTRY.call("system_build", ws_ctx, {**SOLVATED, "structure": sel.artifacts[0].path,
                                                   "ligands": ligands})
    assert built.ok is (stops != "system_build"), built.summary
    if stops == "system_build":
        assert finding in {f.id for f in built.findings}
        assert built.completed_steps == ["pdb2gmx"]
        return
    molecules = [c["molecule"] for c in built.components]
    assert molecules == list(copies)
    assert built.convention_unchecked == (["ZNC"] if case == "zinc centre" else [])
    top = ws.resolve(built.topology).read_text()
    types = ws.resolve(built.topology).with_name("complex_atomtypes.itp").read_text()
    assert [ln.split()[0] for ln in types.splitlines()[2:]].count("c3") == 1
    assert all(f'#include "{m}.itp"' in top for m in molecules)


def _ar1(phi, n, seed, transient=0.0, tau_ps=0.0, dt_ps=2.0):
    import numpy as np

    rng = np.random.default_rng(seed)
    x, e = np.zeros(n), rng.normal(size=n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    t = np.arange(n) * dt_ps
    return t, x + (transient * np.exp(-t / tau_ps) if tau_ps else 0.0)


# (AR(1) coefficient, its exact statistical inefficiency (1 + phi) / (1 - phi))
INEFFICIENCY = [(0.0, 1.0), (0.5, 3.0), (0.8, 9.0)]


@pytest.mark.parametrize(("phi", "exact"), INEFFICIENCY)
def test_statistical_inefficiency_is_that_of_the_process(phi, exact):
    from myrmidon.analysis.convergence import statistical_inefficiency

    _, x = _ar1(phi, 50000, seed=3)
    assert statistical_inefficiency(x) == pytest.approx(exact, rel=0.15)


def test_the_settled_part_starts_after_the_transient_and_the_verdict_is_the_criterions():
    """A relaxation of 50 units with a 400 ps time constant on top of noise: the settled
    part begins once the transient is inside the noise, and no criterion means no verdict."""
    from myrmidon.analysis.convergence import describe

    t, y = _ar1(0.5, 5000, seed=0, transient=50.0, tau_ps=400.0)
    free = describe("T", t, y, "K", None, None)
    assert 1200 <= free.equilibrated_from_ps <= 3600
    assert free.criterion_met is None
    assert describe("T", t, y, "K", 1.0, 3.0).criterion_met is True
    # a 1 K/ns ramp: nearly all of it is discarded, and the flat-looking end is no verdict
    ramp = describe("T", t, y + 1e-3 * t, "K", 0.5, None)
    assert ramp.discarded_fraction > 0.5 and ramp.criterion_met is None
    whole = describe("T", t, y + 1e-3 * t, "K", 0.5, None, min_settled=0.0)
    assert whole.criterion_met is not None


@pytest.mark.parametrize(("name", "content", "ok"), [
    ("density.xvg", None, True),
    ("rmsd.npz", "time_ps", True),
    ("rmsf.npz", "atom_index", False),
])
def test_the_sensor_reads_time_series_and_only_those(ws_ctx, name, content, ok):
    import numpy as np

    ws = ws_ctx.workspace
    stage = ws.stage("analysis")
    t, y = _ar1(0.5, 400, seed=1)
    path = stage / name
    if content is None:
        rows = "".join(f"{a:.1f} {b + 1000:.4f}\n" for a, b in zip(t, y, strict=True))
        path.write_text('@    title "x"\n@ s0 legend "Density"\n' + rows)
    else:
        np.savez(path, **{content: t, name.split(".")[0]: y})
    obs = REGISTRY.call("observable_measure", ws_ctx, {"data": ws.relpath(path)})
    assert obs.ok is ok, obs.summary
    if ok:
        assert obs.series[0].criterion_met is None and obs.series[0].effective_samples > 10


FOUR_ATOMS_GRO = """\
four atoms
    4
    1MOL      C    1   1.000   1.000   1.000
    1MOL      O    2   1.150   1.000   1.000
    1MOL      H    3   1.000   1.120   1.000
    1MOL      N    4   1.000   1.000   1.090
   5.00000   5.00000   5.00000
"""
FOUR_ATOMS_TOP = """\
[ moleculetype ]
MOL 3
[ atoms ]
1 c 1 MOL C 1 0.5
2 o 1 MOL O 1 -0.5
3 h 1 MOL H 1 0.1
4 n 1 MOL N 1 -0.1
[ system ]
four atoms
[ molecules ]
MOL 1
"""


def _four_atoms(ws):
    mda = pytest.importorskip("MDAnalysis")
    stage = ws.stage("input")
    (stage / "mol.gro").write_text(FOUR_ATOMS_GRO)
    (stage / "mol.top").write_text(FOUR_ATOMS_TOP)
    (stage / "em.mdp").write_text(EM_MDP)
    (stage / "rerun.mdp").write_text(GOOD_MDP + "nstfout = 1\n")
    u = mda.Universe(str(stage / "mol.gro"))
    with mda.Writer(str(stage / "ref.trr"), n_atoms=4) as w:
        for i in range(4):
            u.atoms.positions = u.atoms.positions + 0.1
            u.trajectory.ts.time = float(i)
            w.write(u.atoms)
    return stage


def test_frames_are_minimised_and_reevaluated_under_one_topology(ws_ctx):
    """The two runs a force-field comparison is built from: frames of a reference minimised
    under a topology, measured against the reference; and the same frames re-evaluated for
    the topology's forces. Each is a stage, whichever job it comes to."""
    from tests.conftest import approved_study

    ws = ws_ctx.workspace
    _four_atoms(ws)
    approved_study(ws_ctx, "01_input/mol.gro", "01_input/mol.top", [
        {"name": "frames", "kind": "minimize", "steps": 10,
         "scan": {"parameter": "frames", "values": [0, 2, 3]}},
        {"name": "again", "kind": "single_point", "starts_from": "frames"}])
    frames = {"trajectory": "01_input/ref.trr"}
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "frames",
                                                   "structure": "01_input/mol.gro"}).ok
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "frames", "inputs": frames,
                                              "walltime_min": 5})
    assert job.ok, job.summary
    done = _wait_for_job(ws_ctx, job.job_id)
    assert done.ok, done.summary
    assert (done.n_requested, done.n_minimised, done.n_converged) == (3, 3, 3)
    minimised = next(a.path for a in done.artifacts if a.role == "trajectory")
    geometry = REGISTRY.call("observable_measure", ws_ctx, {
        "structure": "01_input/mol.gro", "trajectory": minimised, "metric": "pair_distance",
        "pairs": {"C-O": [1, 2]}, "reference": "01_input/ref.trr"})
    assert geometry.ok, geometry.summary
    assert geometry.n_frames == 3 and geometry.mae is not None

    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "again",
                                                   "structure": "01_input/mol.gro"}).ok
    rerun = REGISTRY.call("stage_run", ws_ctx, {"stage": "again", "inputs": frames,
                                                "walltime_min": 5})
    assert rerun.ok, rerun.summary
    collected = _wait_for_job(ws_ctx, rerun.job_id)
    assert collected.ok, collected.summary
    assert {"trajectory", "energy", "log"} <= {a.role for a in collected.artifacts}


# (the submission, whether the partition bills whole 48-core nodes, the (ranks, threads)
# booked when the call leaves them unset): a run fills the node with ranks; the frame
# minimiser is one driver process, so the node goes to its threads
GROMACS_FIXTURES = Path(__file__).parents[1] / "fixtures"
TRPCAGE_TOP = GROMACS_FIXTURES / "gromacs" / "pdb2gmx_trpcage" / "topol.top"
TRPCAGE_ATOMS = 304
TRPCAGE_ALL = 334  # 304 protein atoms and 10 three-site waters
SPLIT_NDX = (f"[ System ]\n{' '.join(map(str, range(1, TRPCAGE_ALL + 1)))}\n"
             f"[ Protein_Other ]\n{' '.join(map(str, range(1, TRPCAGE_ATOMS + 1)))}\n"
             "[ Water_and_ions ]\n"
             f"{' '.join(map(str, range(TRPCAGE_ATOMS + 1, TRPCAGE_ALL + 1)))}\n")

# (topology, index, force field, define, tc-grps): what a system's own files decide
SYSTEM_FACTS = [
    (GROMACS_FIXTURES / "acetone" / "acetone_equilibrated.top", None, "amber03", "", "System"),
    # pdb2gmx's own topology: the protein's POSRES, not the water's POSRES_WATER
    (TRPCAGE_TOP, None, "amber99sb-ildn", "-DPOSRES", "Protein Non-Protein"),
    # an index that splits the system into solute and Water_and_ions couples those two
    (TRPCAGE_TOP, SPLIT_NDX, "amber99sb-ildn", "-DPOSRES", "Protein_Other Water_and_ions"),
    ('#include "charmm36-jul2022.ff/forcefield.itp"\n', None, "charmm36-jul2022", "",
     "System"),
    ("[ system ]\nno force field named\n", None, None, "", "System"),
]


@pytest.mark.parametrize("top,ndx,family,define,tc_grps", SYSTEM_FACTS)
def test_what_a_systems_own_files_decide(tmp_path, top, ndx, family, define, tc_grps):
    from myrmidon.engines.gromacs.system import (
        coupling_groups,
        forcefield,
        restraint_defines,
        starting_state,
    )

    if isinstance(top, str):
        (tmp_path / "topol.top").write_text(top)
        top = tmp_path / "topol.top"
    index = None
    if ndx:
        index = tmp_path / "index.ndx"
        index.write_text(ndx)
    fam = forcefield(top)
    assert (fam.value if fam else None) == family
    assert restraint_defines(top, []).value == define
    groups = coupling_groups(top, [], index)
    assert groups.value == tc_grps and groups.origin.startswith("system:coupling_groups")
    # a structure with velocities continues a run; one without starts from rest
    for gro, continues in ((GROMACS_FIXTURES / "gromacs" / "trpcage_water.gro", False),
                           (GROMACS_FIXTURES / "acetone" / "acetone_equilibrated.gro", True)):
        state = {f.key: f.value for f in starting_state(gro)}
        assert state == {"continuation": "yes" if continues else "no",
                         "gen-vel": "no" if continues else "yes"}


# (the make_ndx commands, a repeated group name is said): a rename is said with what the
# group holds, and a name two groups share is a finding; commands written as one quoted
# string, a line each, are the same commands
RENAMES = [
    (["name 1 Renamed"], False),
    (["name 1 water"], True),  # GROMACS matches a group's name whatever its case
    ("'name 1 Renamed'", False),
    ('"r SOL\nname 1 Renamed"', True),  # both ran: r SOL makes a second SOL
    (['"SOL"', "name 1 Renamed"], True),  # a quoted name copies that group: a second SOL
]


@pytest.mark.parametrize("commands,repeated", RENAMES)
def test_a_rename_is_said_with_what_the_group_holds(ws_ctx, solvated, commands, repeated):
    obs = REGISTRY.call("gmx_make_ndx", ws_ctx, {
        "structure": solvated["structure"], "commands": commands, "output": "index.ndx"})
    assert obs.ok, obs.summary
    assert obs.summary.count("renamed") == 1 and obs.summary.count(" to ") == 1
    assert "atoms)" in obs.summary.split("renamed")[1]
    assert ("NDX_GROUP_NAME_REPEATED" in {f.id for f in obs.findings}) is repeated


# (the run's integrator, what the walltime kill advises): a minimisation has no checkpoint
STOPPED = [("md", "continue_run"), ("steep", "writes no checkpoint")]


@pytest.mark.parametrize("integrator,advice", STOPPED)
def test_a_run_killed_at_its_walltime_is_told_how_to_go_on(tmp_path, integrator, advice):
    from myrmidon.engines.gromacs.parse import walltime_diagnosis

    text = f"   integrator                     = {integrator}\n   nsteps = 50000\n"
    log = tmp_path / "run.log"
    log.write_text(text)
    assert advice in walltime_diagnosis(log, text)


def test_a_continuation_extends_the_run_input_that_wrote_the_checkpoint(ws_ctx):
    """Each extension goes further than the last; preparing the stage afresh starts a new line,
    and what continues then is that one, never an older extension in the same directory."""
    import re

    from tests.conftest import NVT_STAGE, approved_study, prepare_and_run, wait_for

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    (stage / "conf.gro").write_text(
        "mock\n 3\n" + "    1ALA     CA    1   0.1   0.2   0.3\n" * 3 + "   2.5 2.5 2.5\n")
    (stage / "topol.top").write_text("[ system ]\nMock\n[ molecules ]\nProtein 1\n")
    approved_study(ws_ctx, "01_input/conf.gro", "01_input/topol.top", [NVT_STAGE])

    def steps_of(submitted):
        dump = ws.resolve(submitted.command[submitted.command.index("-s") + 1]).read_text()
        return int(re.search(r"nsteps\s*=\s*(\S+)", dump).group(1))

    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0})
    assert not refused.ok
    _, first = prepare_and_run(ws_ctx, "nvt", {"structure": "01_input/conf.gro"})
    assert wait_for(ws_ctx, first.job_id).ok
    miswritten = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0})
    assert miswritten.error.code == "STAGE_EXTEND_WITHOUT_CONTINUE"
    reach = []
    for _ in range(2):
        extended = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                                       "extend_ps": 1.0})
        assert extended.ok, extended.summary
        assert wait_for(ws_ctx, extended.job_id).ok
        reach.append(steps_of(extended))
    assert reach[1] > reach[0] > NVT_STAGE["steps"]
    _, again = prepare_and_run(ws_ctx, "nvt", {"structure": "01_input/conf.gro"})
    assert wait_for(ws_ctx, again.job_id).ok
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True})
    assert goes_on.ok, goes_on.summary
    assert steps_of(goes_on) == NVT_STAGE["steps"]


# (what an output is named, the stage the tool writes into, the file — or refused): the
# file name, into the tool's own stage, whatever directory the call names with it — but
# never through another directory onto a file the stage already holds ("held.gro")
OUTPUTS = [("em.tpr", "01_em", "01_em/em.tpr"), ("01_em/em.tpr", "01_em", "01_em/em.tpr"),
           ("02_nvt/em.tpr", "01_em", "01_em/em.tpr"), ("a/01_em/em.tpr", "01_em",
                                                       "01_em/em.tpr"), ("..", "01_em", None),
           ("held.gro", "01_em", "01_em/held.gro"), ("02_nvt/held.gro", "01_em", None)]


@pytest.mark.parametrize("name,stage,written", OUTPUTS)
def test_an_output_is_written_into_the_tools_own_stage(tmp_path, name, stage, written):
    from myrmidon.engines.inputs import stage_output
    from myrmidon.errors import MyrmidonError

    (tmp_path / stage).mkdir()
    (tmp_path / stage / "held.gro").write_text("")
    if written is None:
        with pytest.raises(MyrmidonError):
            stage_output(tmp_path / stage, name)
    else:
        assert stage_output(tmp_path / stage, name) == tmp_path / written


def test_the_parts_of_a_system_are_read_from_its_topology(tmp_path):
    from myrmidon.engines.gromacs.system import subsystems_of

    (tmp_path / "topol.top").write_text(
        "[ moleculetype ]\nProtein_chain_A 3\n[ atoms ]\n"
        "1 CT 1 ALA CA 1 0.1 12\n2 CT 1 ALA CB 2 0.0 12\n"
        "[ moleculetype ]\nLIG 3\n[ atoms ]\n1 c3 1 LIG C1 1 0.5 12\n2 c3 1 LIG C2 2 0.5 12\n"
        "[ moleculetype ]\nPOPC 3\n[ atoms ]\n1 c3 1 POPC C1 1 0 12\n2 c3 1 POPC C2 1 0 12\n"
        '#include "heme.itp"\n#include "ions.itp"\n'
        "[ system ]\nx\n[ molecules ]\n"
        "Protein_chain_A 1\nLIG 2\nPOPC 64\nHEM 1\nSOL 100\nNA 3\nCL 2\n")
    parts = subsystems_of(tmp_path / "topol.top", [])
    assert {k: v["kind"] for k, v in parts.items()} == {
        "protein": "protein", "ligand": "ligand", "membrane": "membrane",
        "cofactor": "cofactor", "solvent": "solvent", "ions": "ions"}
    assert parts["ligand"]["charge"] == 2.0  # both copies
    assert parts["cofactor"]["charge"] is None  # its definition was not read
    assert parts["ions"]["molecules"] == ["NA", "CL"]


BLOCK = "           Step           Time\n          {:d}       {:.5f}\n"
# (the log, its job's walltime) -> ns/day: a fresh run's segment from zero; a continuation
# appended after its parent's log, its own segment only
PACES = [
    ("There are: 33506 Atoms\n" + BLOCK.format(0, 0.0) + BLOCK.format(25000, 50.0), 7.2),
    ("There are: 33506 Atoms\n" + BLOCK.format(0, 0.0) + BLOCK.format(5000000, 10000.0)
     + "Reading checkpoint file md.cpt\n" + BLOCK.format(5000000, 10000.0)
     + BLOCK.format(5025000, 10050.0), 7.2),
    # a minimisation stopped at its walltime: its "Time" counts steps, no pace
    ("There are: 33506 Atoms\nInput Parameters:\n   integrator                     = steep\n"
     + BLOCK.format(0, 0.0) + BLOCK.format(10995, 10995.0), None),
]


@pytest.mark.parametrize("text,ns_per_day", PACES)
def test_a_run_stopped_at_its_walltime_measures_the_pace_its_retry_is_sized_from(
        tmp_path, text, ns_per_day):
    from myrmidon.execution.backend import Resources
    from myrmidon.execution.pace import stopped_pace

    log = tmp_path / "md.log"
    log.write_text(text)
    pace = stopped_pace(log, Resources(ntasks=48, walltime_min=10), "here")
    if ns_per_day is None:
        assert pace is None
    else:
        assert (pace.atoms, pace.cores, round(pace.ns_per_day, 2)) == (33506, 48, ns_per_day)


LIG_ITP = """[ moleculetype ]
LIG 3
[ atoms ]
#ifdef ALT
1 c3 1 LIG C1 1 -0.2 12
#else
1 c3 1 LIG C1 1 0.1 12
#endif
2 c3 1 LIG C2 2 0.0 12
3 c3 1 LIG C3 3 0.0 12
"""
MANIFEST_TOP = """#include "amber99sb-ildn.ff/forcefield.itp"
#include "lig.itp"
#ifdef POSRES_LIG
#include "posre_lig.itp"
#endif
#include "amber99sb-ildn.ff/tip3p.itp"
[ system ]
x
[ molecules ]
LIG 2
SOL 2
"""
_ROWS = [(1, "LIG", "C1"), (1, "LIG", "C2"), (1, "LIG", "C3"), (2, "LIG", "C1"),
         (2, "LIG", "C2"), (2, "LIG", "C3"), (3, "SOL", "OW"), (3, "SOL", "HW1"),
         (3, "SOL", "HW2"), (4, "SOL", "OW"), (4, "SOL", "HW1"), (4, "SOL", "HW2")]


def _manifest_system(stage, rows=_ROWS, top=MANIFEST_TOP):
    (stage / "lig.itp").write_text(LIG_ITP)
    (stage / "posre_lig.itp").write_text("[ position_restraints ]\n1 1 1000 1000 1000\n")
    (stage / "topol.top").write_text(top)
    (stage / "conf.gro").write_text("x\n" + f"{len(rows):5d}\n" + "".join(
        f"{r:5d}{rn:<5s}{an:>5s}{i + 1:5d}{0.1 * i:8.3f}{0.2:8.3f}{0.3:8.3f}\n"
        for i, (r, rn, an) in enumerate(rows)) + "   2.0 2.0 2.0\n")
    return {"topology": stage / "topol.top", "structure": stage / "conf.gro"}


# (what changes after the manifest is written, whether it is reused): it holds while every
# file it was read from hashes the same under the same context, inactive restraint includes
# and the deposit's residue map among them; a corrupt one, or one of another schema, is
# produced again, to the same digest when nothing it reads has changed
MANIFEST_REUSE = [
    (None, True),
    ("included itp", False),
    ("inactive restraint include", False),
    ("residue map", False),
    ("defines", False),
    ("include path resolves another source", False),
    ("corrupt", False),
    ("other schema", False),
]


@pytest.mark.parametrize("change,reused", MANIFEST_REUSE)
def test_a_systems_manifest_is_reused_only_while_what_it_was_read_from_holds(
        ws_ctx, change, reused):
    import json

    from myrmidon.core.manifest import Context
    from myrmidon.engines.facts import manifest_location, system_manifest
    from myrmidon.engines.structure import RESIDUE_MAP_FILE

    stage = ws_ctx.workspace.stage("input")
    files = _manifest_system(stage)
    first = system_manifest(ws_ctx, files)
    where = manifest_location(ws_ctx.workspace, files["topology"])
    assert where == stage / "topol.top.system.json" and where.is_file()
    assert first.status == "resolved" and first.closure_verified
    context = None
    if change == "included itp":
        (stage / "lig.itp").write_text(LIG_ITP.replace("0.0 12", "0.00 12", 1))
    elif change == "inactive restraint include":
        (stage / "posre_lig.itp").write_text("[ position_restraints ]\n2 1 1000 1000 1000\n")
    elif change == "residue map":
        (ws_ctx.workspace.root / RESIDUE_MAP_FILE).write_text(json.dumps({"1": "A:LIG1"}))
    elif change == "defines":
        context = Context(defines=["-DALT"])
    elif change == "include path resolves another source":
        other = stage / "other"
        other.mkdir()
        (other / "lig.itp").write_text(LIG_ITP)
        (stage / "lig.itp").unlink()
        context = Context(include_paths=[str(other)])
    elif change == "corrupt":
        where.write_text(where.read_text()[:-40])
    elif change == "other schema":
        where.write_text(where.read_text().replace('"schema_version": 1', '"schema_version": 0'))
    held = where.read_bytes()
    again = system_manifest(ws_ctx, files, context)
    assert (where.read_bytes() == held) is reused
    # the same inputs read the same way are the same manifest, whether reused or not
    assert (again.digest == first.digest) is (change in (None, "corrupt", "other schema"))
    if change == "defines":  # the supplied context and the parameters it selects
        assert again.context.defines == ["-DALT"] and again.n_atoms == first.n_atoms
        assert again.templates["LIG"][0].charge == -0.2
    assert system_manifest(ws_ctx, files, context).model_dump() == again.model_dump()


# (the system, what the manifest states): identical ligands are distinct components; a
# restraint switch covers each copy; an include grompp cannot find and a count the
# coordinates do not match are grompp's findings, with no ranges; atom names that differ
# leave the structure's correspondence unresolved even though grompp ran
MANIFEST_STATES = [
    ("two ligands", {"components": ["LIG#1", "LIG#2", "SOL#1-2"],
                     "posres": ["LIG#1", "LIG#2"], "structure": "verified"}),
    ("missing include", {"components": [], "finding": "GROMPP_FATAL"}),
    ("count mismatch", {"components": [], "finding": "GROMPP_FATAL"}),
    ("names differ", {"components": ["LIG#1", "LIG#2", "SOL#1-2"],
                      "structure": "unresolved"}),
    # a switch the context already has on is credited with its own atoms only, and so is
    # one scanned on top of it
    ("context switches one on", {"components": ["LIG#1", "LIG#2", "SOL#1-2"],
                                 "structure": "verified",
                                 "covers": {"POSRES_LIG": [1], "POSRES_ALL": [2, 3]}}),
]


@pytest.mark.parametrize("system,states", MANIFEST_STATES)
def test_what_a_systems_manifest_states(ws_ctx, system, states):
    from myrmidon.core.manifest import Context
    from myrmidon.engines.facts import system_manifest
    from myrmidon.engines.gromacs.run import grompp_errors

    stage = ws_ctx.workspace.stage("input")
    rows, top = _ROWS, MANIFEST_TOP
    if system == "missing include":
        top = top.replace('"lig.itp"', '"absent.itp"')
    elif system == "count mismatch":
        rows = _ROWS[:-3]
    elif system == "names differ":
        rows = [(1, "LIG", "CX"), *_ROWS[1:]]
    context = None
    if system == "context switches one on":
        (stage / "posre_all.itp").write_text("[ position_restraints ]\n2 1 500 500 500\n"
                                             "3 1 500 500 500\n")
        top = top.replace('#include "posre_lig.itp"\n#endif\n', '#include "posre_lig.itp"\n'
                          '#endif\n#ifdef POSRES_ALL\n#include "posre_all.itp"\n#endif\n')
        context = Context(defines=["-DPOSRES_LIG"])
    made = system_manifest(ws_ctx, _manifest_system(stage, rows, top), context)
    assert [c.id for c in made.components] == states["components"]
    if "finding" in states:
        assert made.status == "unresolved" and made.n_atoms == 0
        fixture = {"missing include": "grompp_include_missing.err",
                   "count mismatch": "grompp_coordinate_count.err"}[system]
        assert grompp_errors((GMX_FIXTURES / fixture).read_text())[0].id == states["finding"]
        return
    assert made.correspondence["structure"].status == states["structure"]
    assert (made.status == "resolved") is (states["structure"] == "verified")
    if "posres" in states:
        cover = made.capabilities["gromacs:define:POSRES_LIG"]
        assert cover.context.defines == ["-DPOSRES_LIG"]
        assert [(c.molecule, c.atoms, c.components) for c in cover.coverage] == [
            ("LIG", [1], states["posres"])]
        assert [made.atom(o)[0] for o in (1, 4, 7, 12)] == ["LIG#1", "LIG#2", "SOL#1",
                                                             "SOL#2"]
    for switch, atoms in states.get("covers", {}).items():
        assert [c.atoms for c in made.capabilities[f"gromacs:define:{switch}"].coverage] == [
            atoms]


SELECTION_TOP = """#include "amber99sb-ildn.ff/forcefield.itp"
[ moleculetype ]
Protein_chain_A 3
[ atoms ]
1 N 56 ALA N 1 -0.30 14
2 C 56 ALA CA 2 0.30 12
3 N 57 HIE N 3 -0.25 14
4 C 57 HIE CA 4 0.20 12
[ moleculetype ]
Protein_chain_B 3
[ atoms ]
1 N 57 GLY N 1 0.0 14
2 C 57 GLY CA 2 0.0 12
#include "lig.itp"
#include "amber99sb-ildn.ff/tip3p.itp"
[ system ]
x
[ molecules ]
Protein_chain_A 1
Protein_chain_B 1
LIG 2
SOL 2
"""
#: (resnr, resname, name, x, y, z): chain A's residue 57 reaches the first ligand, the second
#: water reaches it only across the periodic boundary of the 2 nm box
SELECTION_ATOMS = [
    (56, "ALA", "N", 1.2, 1.0, 1.0), (56, "ALA", "CA", 1.4, 1.0, 1.0),
    (57, "HIE", "N", 0.8, 1.0, 1.0), (57, "HIE", "CA", 0.45, 1.0, 1.0),
    (57, "GLY", "N", 1.0, 0.2, 1.0), (57, "GLY", "CA", 1.0, 0.4, 1.0),
    (1, "LIG", "C1", 0.05, 1.0, 1.0), (1, "LIG", "C2", 0.15, 1.0, 1.0),
    (1, "LIG", "C3", 0.25, 1.0, 1.0),
    (2, "LIG", "C1", 1.0, 1.6, 1.0), (2, "LIG", "C2", 1.1, 1.6, 1.0),
    (2, "LIG", "C3", 1.2, 1.6, 1.0),
    (3, "SOL", "OW", 1.0, 1.0, 1.6), (3, "SOL", "HW1", 1.05, 1.0, 1.6),
    (3, "SOL", "HW2", 0.95, 1.0, 1.6),
    (4, "SOL", "OW", 1.95, 1.0, 1.0), (4, "SOL", "HW1", 1.90, 1.0, 1.0),
    (4, "SOL", "HW2", 1.95, 1.3, 1.0),
]


def _near(**within):
    return {"of": "solvent", "within": {"of": "LIG#1", "distance_nm": 0.3,
                                        "coordinates": "input/conf.gro", **within}}


# (a reference or a definition, the atoms it denotes and their charge sum, or the finding):
# identical ligands are distinct ids and their molecule an ambiguous alias; a residue number
# two chains share selects both, a deposit label one; a subset's charge is its own atoms'
# (fractional, and still a selection); a distance is measured once, periodic or not, and a
# residue is taken whole when asked
SELECTIONS = [
    ("LIG#2", [(10, 12)], 0.1),
    ("ligand", [(7, 12)], 0.2),
    ("LIG", "SELECTION_AMBIGUOUS", ["LIG#1", "LIG#2"]),
    ("ALA", "SELECTION_UNKNOWN", None),  # a residue inside a polymer names no component
    ("SOL#2", [(16, 18)], 0.0),
    ({"of": "protein", "residues": ["57"]}, [(3, 6)], -0.05),
    ({"of": "protein", "residues": ["A:57"], "numbering": "deposit"}, [(3, 4)], -0.05),
    ({"of": "protein", "residues": ["A:HIS57"], "numbering": "deposit"}, [(3, 4)], -0.05),
    ({"of": "protein", "residues": ["99"]}, "SELECTION_RESIDUE_ABSENT", None),
    ({"of": "protein", "residues": ["56-57", "57"]}, [(1, 6)], -0.05),  # one atom, once
    (_near(include="residues"), [(16, 18)], 0.0),
    (_near(), [(16, 17)], -0.417),
    (_near(periodic=False), "SELECTION_EMPTY", None),
    # the same atoms in a file nothing recorded relates to the system's structure
    (_near(coordinates="input/moved.gro"), "SELECTION_COORDINATES_UNRELATED", None),
    ({"of": "protein", "within": {"of": "LIG#1", "distance_nm": 0.25, "periodic": False,
                                  "coordinates": "input/conf.gro", "include": "residues"}},
     [(3, 4)], -0.05),
    ("pocket", [(3, 4)], -0.05),
    # a schema 2 subsystem: by its name when the manifest has it, else its molecules, then
    # its residue numbers; a chain, which the manifest does not carry, is a finding
    (("ligand", {"kind": "ligand", "resnames": ["LIG"]}), [(7, 12)], 0.2),
    (("receptor", {"kind": "protein", "molecules": ["Protein_chain_A"]}), [(1, 4)], -0.05),
    (("site", {"kind": "protein", "molecules": ["Protein_chain_A"], "resid": [57]}),
     [(3, 4)], -0.05),
    (("peptide", {"kind": "protein", "molecules": ["Protein_chain_B"], "chains": ["B"]}),
     "SELECTION_LEGACY_CHAIN", None),
]


@pytest.mark.parametrize("ref,atoms,charge", SELECTIONS)
def test_one_reference_is_one_set_of_atoms(ws_ctx, ref, atoms, charge):
    import json

    from myrmidon.analysis.selection import SelectionFinding, resolve
    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.engines.facts import system_manifest
    from myrmidon.engines.structure import RESIDUE_MAP_FILE

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    (stage / "lig.itp").write_text(LIG_ITP)
    (stage / "topol.top").write_text(SELECTION_TOP)
    (stage / "conf.gro").write_text("x\n" + f"{len(SELECTION_ATOMS):5d}\n" + "".join(
        f"{r:5d}{rn:<5s}{an:>5s}{i + 1:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n"
        for i, (r, rn, an, x, y, z) in enumerate(SELECTION_ATOMS)) + "   2.0 2.0 2.0\n")
    (ws.root / RESIDUE_MAP_FILE).write_text(json.dumps(
        {"1": "A:ALA56", "2": "A:HIS57", "3": "B:GLY57"}))
    manifest = system_manifest(ws_ctx, {"topology": stage / "topol.top",
                                        "structure": stage / "conf.gro"})
    assert manifest.correspondence["deposit"].status == "verified"
    selections = {"pocket": SelectionDefinition(
        of="protein", residues=["A:57"], numbering="deposit")}
    if isinstance(ref, dict):
        ref = SelectionDefinition.model_validate(json.loads(json.dumps(ref).replace(
            "input/", ws.relpath(stage) + "/")))
    (stage / "moved.gro").write_text((stage / "conf.gro").read_text().replace("x\n", "y\n", 1))
    if isinstance(ref, tuple):  # as a schema 2 mandate states it
        from myrmidon.analysis.selection import legacy
        from myrmidon.core.mandate import Subsystem

        ref = (ref[0], Subsystem.model_validate(ref[1]))
    found = (legacy(manifest, *ref, ws) if isinstance(ref, tuple)
             else resolve(manifest, ref, selections, ws))
    if isinstance(atoms, str):
        assert isinstance(found, SelectionFinding) and found.code == atoms
        assert charge is None or found.candidates == charge
        return
    assert (found.spans, found.charge, found.manifest) == (atoms, charge, manifest.digest)
    if isinstance(ref, SelectionDefinition) and ref.within is not None:
        assert found.coordinates["frame"] == 0 and len(found.coordinates["sha256"]) == 64
    again = legacy(manifest, *ref, ws) if isinstance(ref, tuple) else resolve(
        manifest, ref, selections, ws)
    assert again.digest == found.digest  # one definition, one identity
    # every consumer reads those atoms: a measurement by MDAnalysis's 0-based index, a QM
    # region by prepqm's 1-based id, each span once
    import MDAnalysis as mda

    from myrmidon.analysis.selection import index_selection
    from myrmidon.engines.mimic.partition import atom_selections

    u = mda.Universe(str(stage / "conf.gro"))
    assert [int(i) + 1 for i in u.select_atoms(index_selection(found.spans)).indices] \
        == found.atoms()
    ids = {int(w) for cmd in atom_selections(found.spans) for w in cmd.split() if w.isdigit()}
    assert ids == {a for span in found.spans for a in span}


def _restrained_manifest():
    """A protein of four atoms (one a hydrogen) and two copies of a ligand of three, with
    the switches a topology gives them: the protein's heavy atoms, the ligand's in every
    copy, and one shared macro holding an atom of each at another force constant."""
    from myrmidon.core.manifest import Capability, Component, Coverage, Manifest, TemplateAtom

    def atoms(resname, *names):
        return [TemplateAtom(name=n, resname=resname, resnr=1, charge=0.0) for n in names]

    def switch(*coverage):
        return Capability(context={"defines": []}, coverage=[
            Coverage(molecule=m, atoms=a, parameters=[["1", k, k, k]], components=c)
            for m, a, k, c in coverage])

    protein, lig = ["Protein_chain_A#1"], ["LIG#1", "LIG#2"]
    return Manifest(
        n_atoms=10, templates={"Protein_chain_A": atoms("ALA", "N", "CA", "C", "H"),
                               "LIG": atoms("LIG", "C1", "C2", "H1")},
        components=[Component(id="Protein_chain_A#1", molecule="Protein_chain_A",
                              kind="protein", index=1, start=1, atoms_per_copy=4),
                    *(Component(id=f"LIG#{n}", molecule="LIG", kind="ligand", index=n,
                                start=5 + 3 * (n - 1), atoms_per_copy=3) for n in (1, 2))],
        capabilities={
            "gromacs:define:POSRES": switch(("Protein_chain_A", [1, 2, 3], "1000", protein)),
            "gromacs:define:POSRES_LIG": switch(("LIG", [1, 2], "1000", lig)),
            "gromacs:define:POSRES_PAIR": switch(("Protein_chain_A", [1], "500", protein),
                                                 ("LIG", [1], "500", lig))}).sealed()


# (each request: the atoms it asks — None for a schema 2 word —, its target's, the force
# constant it states; the switches turned on, the rows generated by molecule (atom, force
# constant), whether it cannot be met). Switches are taken only when wholly inside what is
# asked, at the force constant stated for their atoms, no atom by two; what none holds is
# generated where every copy asks it alike at a force constant stated or agreed, else said.
RESTRAINT_PLANS = [
    ([({1, 2, 3}, {1, 2, 3, 4}, None)], ["POSRES"], {}, False),
    ([({1, 2, 3, 4}, {1, 2, 3, 4}, None)], ["POSRES"], {"Protein_chain_A": [(4, 1000)]}, False),
    ([({5, 6, 8, 9}, set(range(5, 11)), None)], ["POSRES_LIG"], {}, False),
    ([({5, 6}, {5, 6, 7}, None)], [], {}, True),  # one copy: rows act on both
    ([({1}, {1, 2, 3, 4}, None)], [], {}, True),  # the system's switches agree on no constant
    ([({1}, {1, 2, 3, 4}, 300.0)], [], {"Protein_chain_A": [(1, 300)]}, False),
    ([({1, 2, 3}, {1, 2, 3, 4}, 100.0)], [],  # the switch holds them at another constant
     {"Protein_chain_A": [(1, 100), (2, 100), (3, 100)]}, False),
    ([({1, 2, 3}, {1, 2, 3, 4}, 100.0), ({1}, {1, 2, 3, 4}, 200.0)], [], {}, True),
    ([(None, {1, 2, 3, 4}, None)], ["POSRES"], {}, False),  # the macro overlaps it: not both
    ([({1, 2, 3}, {1, 2, 3, 4}, None), ({1, 5}, {1, 5}, None)], [], {}, True),
    ([({1, 2, 3}, {1, 2, 3, 4}, None), ({1, 5, 8}, {1, 5, 8}, None)],
     ["POSRES"], {"LIG": [(1, 1000)]}, False),  # atom 1 by one switch, never two
]


@pytest.mark.parametrize("requests,defines,generated,refused", RESTRAINT_PLANS)
def test_restraints_are_met_exactly_or_refused(requests, defines, generated, refused):
    from myrmidon.engines.gromacs.restraints import restraint_plan

    plan = restraint_plan(_restrained_manifest(), [
        (f"r{i}", asked, target, k) for i, (asked, target, k) in enumerate(requests)])
    rows = {m: [(i, float(p[1])) for i, p in r] for m, r in plan.generate.items()}
    assert (sorted(plan.defines) if not refused else [], rows, bool(plan.why)) == (
        defines if not refused else [], generated, refused), plan.why


# (the restraint rows the compile's preprocessed topology holds by molecule, the atoms the
# stage asks): exactly those, each once, or what differs; a row twice is a restraint twice
PREPROCESSED = [
    ({"Protein_chain_A": [1, 2, 3]}, {1, 2, 3}, "exact"),
    ({"Protein_chain_A": [1, 2, 3, 1]}, {1, 2, 3}, "differ"),
    ({"Protein_chain_A": [1, 2]}, {1, 2, 3}, "differ"),
    ({"LIG": [1]}, {5, 8}, "exact"),
]


@pytest.mark.parametrize("held,asked,verdict", PREPROCESSED)
def test_the_compiled_restraints_are_held_to_the_atoms_asked(held, asked, verdict):
    from myrmidon.engines.gromacs.restraints import preprocessed_check

    manifest = _restrained_manifest()
    text = "".join(
        f"[ moleculetype ]\n{mol} 3\n[ atoms ]\n" + "".join(
            f"{i} X 1 {a.resname} {a.name} {i} 0.0 1.0\n"
            for i, a in enumerate(manifest.templates[mol], 1))
        + "[ position_restraints ]\n" + "".join(f"{i} 1 1000 1000 1000\n"
                                                for i in held.get(mol, []))
        for mol in manifest.templates) + "[ system ]\nx\n[ molecules ]\nProtein_chain_A 1\nLIG 2\n"
    record, refused = preprocessed_check(text, manifest, asked)
    assert (record["layout"], record["restraints"], bool(refused)) == (
        "verified", verdict, verdict != "exact")
