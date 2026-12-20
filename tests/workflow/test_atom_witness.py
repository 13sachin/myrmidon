"""Atom-origin acceptance cases. Expected rows come from the supplied inputs."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import pytest
from tests.conftest import FIXTURES, compiles, wait_for
from tests.workflow.test_later_session import _fresh_context
from tests.workflow.test_stages import (
    OXYGENS,
    WATER,
    _approve_origin_runs,
    _call,
    _deposit_rows,
    _exact,
    _mapping,
    _origin,
    _origin_build,
    _origin_read_state,
    _origin_run,
    _storage_bytes,
    _structure,
    _unknown,
    _water_replay,
)
from tests.workflow.test_stages import legacy_origin_records as legacy_origin_records
from tests.workflow.test_stages import origin_selections as origin_selections

from myrmidon.core.observation import delivery_view
from myrmidon.core.tool import REGISTRY

INPUT = FIXTURES / "atom_witness"


def _copy(ctx, name):
    path = ctx.workspace.root / name
    shutil.copyfile(INPUT / name, path)
    return path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reopen(ctx):
    again = _fresh_context(ctx)
    _call(again, "study_open", path=str(ctx.workspace.root))
    return again


def _artifact(obs, role):
    return next(a.path for a in obs.artifacts if a.role == role)


def _created(answer, event, ordinal=None):
    assert answer["status"] == "created", answer
    origin, = answer["origins"]
    assert origin["event"] == event and origin["output"]
    if ordinal is not None:
        assert origin["ordinal"] == ordinal
    assert "serial" not in origin


def _supplied(ctx, product, output, atom, source, row, serial=None):
    expected = {"sha256": _sha(source), "row": row}
    if serial is not None:
        expected["serial"] = serial
    return _exact(ctx, _origin(ctx, atom, product=product, output=output), expected,
                  product.provenance_id)


def _ambiguous(answer, serials):
    assert answer["status"] == "ambiguous", answer
    assert sorted(o["serial"] for o in answer["origins"]) == sorted(serials)
    assert not answer.get("preferred")


@pytest.fixture(scope="session")
def discovered():
    from myrmidon.config import MyrmidonConfig
    from myrmidon.engines.discovery import discover

    config = MyrmidonConfig.load()
    return config, discover(config)


def _real(ctx, discovered, engine):
    config, engines = discovered
    if not engines.get(engine) or not engines[engine].available:
        pytest.skip(f"real {engine} is unavailable through engine discovery")
    # Keep the test's temporary study and simulated batch backend. Only short
    # synchronous engine calls use the configured executables/environment.
    ctx.config = config.model_copy(update={"studies_root": ctx.config.studies_root})
    ctx.engines = engines
    ctx.process = None
    return ctx


def _real_protein(ctx, discovered, *, combined=False, ignore=True):
    _real(ctx, discovered, "gromacs")
    source = ctx.workspace.root / "protein.pdb"
    shutil.copyfile(FIXTURES / "1l2y_model1.pdb", source)
    args = dict(structure=source.name, forcefield="amber99sb-ildn", water="tip3p",
                ignore_hydrogens=ignore)
    if combined:
        return source, _call(ctx, "system_build", **args, solvate=False, neutralize=False)
    return source, _call(ctx, "gmx_pdb2gmx", **args)


# Step 1: a pair supplied by the researcher is the root of the trace.
def test_step1_supplied_solute(ws_ctx):
    product, wet, output = _water_replay(ws_ctx, combined=True, ionize=True)
    source = next(ws_ctx.workspace.root.rglob("acetone_alone.gro"))
    again = _reopen(ws_ctx)
    _supplied(again, product, output, "ACT#1 C1", source, 1)
    # New waters and ions have creation events, even when their coordinates
    # happen to coincide with another molecule's coordinates.
    for atom in ("SOL#1 OW", "SOL#327 HW2"):
        answer = _origin(again, atom, product=product, output=output)
        assert answer["status"] == "created" and answer["origins"][0]["output"] == wet
    for atom in ("NA#1 NA", "CL#1 CL"):
        _created(_origin(again, atom, product=product, output=output), product.provenance_id)


def _supplied_pair(ctx):
    from tests.workflow.test_stages import _gro

    ws = ctx.workspace
    source = ws.root / "supplied.gro"
    source.write_text(_gro("OE2"))
    top = ws.root / "supplied.top"
    # Give the model solute charge +1 so neutralisation replaces one water with CL.
    template = (FIXTURES / "atom_origin" / "glh.top").read_text()
    top.write_text(template.replace("GLH CD  1  0.7", "GLH CD  1  1.7"))
    compiles(ctx.process, top)
    ctx.process.answer("gromacs", "make_ndx", writes={"-o": "[ System ]\n1 2 3 4 5 6 7\n"})
    return source, top


@pytest.mark.xfail(strict=True, reason="Step 1: supplied pair ancestry is missing at the run")
def test_step1_supplied_pair_run(ws_ctx):
    source, top = _supplied_pair(ws_ctx)
    initial = _call(ws_ctx, "system_build", structure=source.name, topology=top.name,
                    water="tip3p", solvate=False, neutralize=False)
    stub = ws_ctx.process
    lines = source.read_text().splitlines()
    new_water = [f"   37{r[5:15]}{i:5d}" + f"{float(r[20:28])+.6:8.3f}" + r[28:]
                 for i, r in enumerate(lines[-4:-1], 8)]
    wet = "\n".join([lines[0], "10", *lines[2:-1], *new_water, lines[-1], ""])
    wet_top = top.read_text().replace("SOL 1", "SOL 2")
    ion_top = top.read_text().replace("[ system ]", "[ moleculetype ]\nCL 1\n"
                                     "[ atoms ]\n1 CL 1 CL CL 1 -1 35.45\n[ system ]")
    ion_top += "CL 1\n"
    ionized = "\n".join([lines[0], "8", *lines[2:-1],
                         "   37CL      CL    8   1.600   1.000   1.000", lines[-1], ""])
    stub.answer("gromacs", "editconf", writes={"-o": source})
    stub.answer("gromacs", "solvate", writes={"-o": wet, "-p": wet_top},
                stderr="Generated solvent containing 3 atoms in 1 residues\n"
                "Number of solvent molecules: 2\n")
    stub.answer("gromacs", "genion", writes={"-o": ionized, "-p": ion_top},
                stderr="Replacing solvent molecule 1 (atom 7) with CL\n",
                stdout="Will try to add 0 NA ions and 1 CL ions.\n")
    stub.answer("gromacs", "grompp", writes={"-o": "compiled\n", "-pp": ion_top,
                "-po": FIXTURES / "gromacs" / "mdout_2021.6_defaults.mdp"})
    built = _call(ws_ctx, "system_build", structure=source.name, topology=top.name,
                  water="tip3p", box_type="cubic", distance_nm=1.2, solvate=True,
                  neutralize=True, positive_ion="NA", negative_ion="CL")
    _approve_origin_runs(ws_ctx, [built])
    prep, job, _ = _origin_run(ws_ctx, built)
    again = _reopen(ws_ctx)
    for atom, row in ((OXYGENS[0], 3), (WATER, 5)):
        _supplied(again, initial, initial.structure, atom, source, row)
        _exact(again, _origin(again, atom, run=f"md@{job.provenance_id}"),
               {"sha256": _sha(source), "row": row}, built.provenance_id,
               prep.provenance_id, job.provenance_id)
    _created(_origin(again, "CL#1 CL", run=f"md@{job.provenance_id}"), built.provenance_id)



def test_step1_real_supplied_water(ws_ctx, discovered):
    _, prep = _real_protein(ws_ctx, discovered)
    ctx, ws = ws_ctx, ws_ctx.workspace
    boxed = _call(ctx, "gmx_editconf", structure=_structure(prep), box_type="cubic",
                  distance_nm=.8)
    wet = _call(ctx, "gmx_solvate", structure=_structure(boxed),
                topology=_artifact(prep, "topology"))
    # Supply a pair from outside the receiving study, including its original waters.
    wet_path = ws.resolve(_structure(wet))
    rows = wet_path.read_text().splitlines()[2:-1]
    first_water = next(i for i, line in enumerate(rows, 1) if line[5:10].strip() == "SOL")
    old_top = ws.resolve(_artifact(wet, "topology"))
    _call(ctx, "study_create", name="supplied", description="Supplied wet protein")
    supplied = ctx.workspace.root / "supplied.gro"
    shutil.copyfile(wet_path, supplied)
    # The converter also writes local topology includes.
    shutil.copytree(old_top.parent, ctx.workspace.root / "topology")
    top = ctx.workspace.root / "topology" / old_top.name
    ions = _call(ctx, "gmx_genion", structure=supplied.name,
                 topology=ctx.workspace.relpath(top), neutralize=True)
    again = _reopen(ctx)
    _supplied(again, ions, _structure(ions), "protein A:1 N", supplied, 1)
    # Find a surviving water by its unchanged OW coordinates, unique in the supplied GRO.
    before = {line[20:44]: i for i, line in enumerate(rows, 1)
              if line[10:15].strip() == "OW"}
    after = ctx.workspace.resolve(_structure(ions)).read_text().splitlines()[2:-1]
    waters = [line for line in after if line[10:15].strip() == "OW"]
    assert waters and first_water <= before[waters[0][20:44]]
    _supplied(again, ions, _structure(ions), WATER, supplied, before[waters[0][20:44]])
    _created(_origin(again, "CL#1 CL", product=ions, output=_structure(ions)),
             ions.provenance_id)


def _peptide_replay(ctx, ignore, contradiction=False):
    source = _copy(ctx, "peptide.pdb")
    rows = [r for r in source.read_text().splitlines() if r.startswith("ATOM")]
    # Output ordering is independent of the index. Terminal oxygen is shifted
    # by the explicit insertion; input H1 and rebuilt H1 coincide.
    order = [3, 2, *[i for i in range(1, 36) if i not in (2, 3, 21)], 21]
    output = [rows[i - 1] for i in order]
    output[-1] = output[-1][:12] + " OC2" + output[-1][16:]
    added = output[-1][:12] + " OC1" + output[-1][16:30] + "   1.000" + output[-1][38:]
    output.insert(-1, added)
    atoms = []
    for i, row in enumerate(output, 1):
        atoms.append(f'{i} {row[76:78].strip()} {int(row[22:26])} {row[17:20]} '
                     f'{row[12:16].strip()} {i} 0 1')
    top = ("[ defaults ]\n1 2 yes 0.5 0.8333\n[ moleculetype ]\nProtein_chain_A 3\n"
           "[ atoms ]\n" + "\n".join(atoms) + "\n[ bonds ]\n" +
           "\n".join(f"{i} {i+1} 1" for i in range(1, 36)) +
           "\n[ system ]\npeptide\n[ molecules ]\n"
           "Protein_chain_A 1\n")
    gro = [f'{int(r[22:26]):5d}{r[17:20]:<5}{r[12:16].strip():>5}{i:5d}' +
           ''.join(f'{float(r[k:k+8])/10:8.3f}' for k in (30, 38, 46))
           for i, r in enumerate(output, 1)]
    heavy = [i for i, r in enumerate(rows, 1) if r[76:78].strip() != "H"]
    indices = [heavy.index(i) + 1 for i in order if i in heavy] if ignore else order[:]
    if contradiction:
        indices[0], indices[1] = indices[1], indices[0]
    ctx.process.answer("gromacs", "pdb2gmx", writes={
        "-o": "peptide\n36\n" + "\n".join(gro) + "\n3 3 3\n", "-p": top,
        "-n": "[ prot_sort ]\n" + " ".join(map(str, indices)) + "\n"})
    ctx.process.answer("gromacs", "grompp", writes={"-o": "compiled\n", "-pp": top})
    return source


# Step 2: index positions refer to the pre-insertion rows, and -ignh changes
# the index domain. Coordinates alone cannot establish that H was retained.
@pytest.mark.parametrize("ignore,combined", [(False, False), (True, False), (True, True)],
                         ids=["kept", "rebuilt", "combined-rebuilt"])
@pytest.mark.xfail(strict=True, reason="Step 2: retained and created converter rows are not traced")
def test_step2_converter(ws_ctx, ignore, combined):
    source = _peptide_replay(ws_ctx, ignore)
    args = dict(structure=source.name, forcefield="amber99sb-ildn", water="tip3p",
                ignore_hydrogens=ignore)
    if combined:
        ws_ctx.process.answer("gromacs", "make_ndx", writes={"-o": "[ System ]\n1\n"})
        built = _call(ws_ctx, "system_build", **args, solvate=False, neutralize=False)
    else:
        built = _call(ws_ctx, "gmx_pdb2gmx", **args)
    again = _reopen(ws_ctx)
    output = _structure(built)
    _supplied(again, built, output, "protein A:1 N", source, 3, 1)
    if ignore:
        _created(_origin(again, "protein A:1 H1", product=built, output=output),
                 built.provenance_id)
    else:
        _supplied(again, built, output, "protein A:1 H1", source, 2, 9)
    _supplied(again, built, output, "protein A:2 OC2", source, 21, 20)
    terminal = _origin(again, "protein A:2 OC1", product=built, output=output)
    assert terminal["status"] in {"unknown", "created"}


def test_step2_contradictory_index(ws_ctx):
    source = _peptide_replay(ws_ctx, True, contradiction=True)
    built = _call(ws_ctx, "gmx_pdb2gmx", structure=source.name, forcefield="amber99sb-ildn",
                  water="tip3p", ignore_hydrogens=True)
    _unknown(_origin(_reopen(ws_ctx), "protein A:1 N", product=built, output=_structure(built)),
             "gmx_pdb2gmx")


@pytest.mark.xfail(strict=True, reason="Step 2: real converter origins are missing")
def test_step2_real_converter(ws_ctx, discovered):
    source, built = _real_protein(ws_ctx, discovered, ignore=True)
    again = _reopen(ws_ctx)
    output = _structure(built)
    _supplied(again, built, output, "protein A:1 N", source, 1, 1)
    _created(_origin(again, "protein A:1 H1", product=built, output=output),
             built.provenance_id)


def _mol2(path):
    text = path.read_text()
    atoms = [row.split() for row in text.split("@<TRIPOS>ATOM\n")[1]
             .split("@<TRIPOS>BOND")[0].splitlines() if row.strip()]
    bonds = [row.split() for row in text.split("@<TRIPOS>BOND\n")[1]
             .split("@<TRIPOS>")[0].splitlines() if row.strip()]
    return atoms, bonds


def _ligand_outputs(mol2, *, shift=0.0):
    """Simulate a converter's files with explicit order and complete bonds."""
    atoms, bonds = _mol2(mol2)
    order = list(reversed(atoms))
    index = {int(row[0]): i for i, row in enumerate(order, 1)}
    gro = [f'    1LIG  {r[1]:>5}{i:5d}' +
           ''.join(f'{float(v)/10+shift:8.3f}' for v in r[2:5])
           for i, r in enumerate(order, 1)]
    atom_rows = [f'{i} {r[1][0]} 1 LIG {r[1]} {i} 0 '
                 f'{dict(C=12.01,O=16,H=1.008)[r[1][0]]}'
                 for i, r in enumerate(order, 1)]
    bond_rows = [f'{index[int(a)]} {index[int(b)]} 1' for _, a, b, _ in bonds]
    itp = ('[ atomtypes ]\nC 12.01 0 A .34 .2\nO 16 0 A .3 .2\nH 1.008 0 A .1 .1\n'
           '[ moleculetype ]\nLIG 3\n[ atoms ]\n' + '\n'.join(atom_rows) +
           '\n[ bonds ]\n' + '\n'.join(bond_rows) + '\n')
    return {"LIG.acpype/LIG_GMX.gro": "ligand\n" + str(len(gro)) + "\n" +
            "\n".join(gro) + "\n3 3 3\n", "LIG.acpype/LIG_GMX.itp": itp,
            "LIG.acpype/LIG_GMX.top": '[ defaults ]\n1 2 yes .5 .8333\n'
            '#include "LIG_GMX.itp"\n[ system ]\nLigand\n[ molecules ]\nLIG 1\n',
            "LIG.acpype/posre_LIG.itp": "[ position_restraints ]\n" + "".join(
                f"{i} 1 1000 1000 1000\n" for i, r in enumerate(order, 1)
                if not r[1].startswith("H")),
            "LIG.acpype/sqm.out": "Calculation Completed\n"}


def _select_copy(ctx, monkeypatch, name="copies.pdb"):
    import httpx

    def offline(*args, **kwargs):
        raise httpx.ConnectError("local bonded input")

    monkeypatch.setattr(httpx, "get", offline)
    source = _copy(ctx, name)
    selection = _call(ctx, "structure_select", structure=source.name, chains=["A"],
                      ligands=["LIG"], build_missing_atoms=False)
    name = selection.ligands[0]["file"]
    return source, selection, next(a.path for a in selection.artifacts if Path(a.path).name == name)


def _parameterize(ctx, source, *, mode="position", booked=False):
    from rdkit import Chem

    from myrmidon.engines.process import Completed

    stub = ctx.process
    inputs = []

    def bonded_input(argv, cwd):
        sdf = next(Path(arg) for arg in argv if arg.endswith(".sdf"))
        mol = Chem.SDMolSupplier(str(cwd / sdf), removeHs=False)[0]
        names = [a.GetProp("name") for a in mol.GetAtoms()]
        positions = mol.GetConformer().GetPositions()
        rows = ["@<TRIPOS>MOLECULE", "LIG", "10 9 1 0 0", "SMALL", "NO_CHARGES",
                "", "@<TRIPOS>ATOM"]
        for i, (name, xyz) in enumerate(zip(names, positions, strict=True), 1):
            kind = {"C2": "C.2", "O1": "O.2"}.get(name, "H" if name.startswith("H") else "C.3")
            rows.append(f"{i} {name} " + " ".join(f"{v:.4f}" for v in xyz) + f" {kind} 1 LIG 0")
        rows.append("@<TRIPOS>BOND")
        rows.extend(f"{i} {b.GetBeginAtomIdx()+1} {b.GetEndAtomIdx()+1} "
                    f"{int(b.GetBondTypeAsDouble())}"
                    for i, b in enumerate(mol.GetBonds(), 1))
        return "\n".join([*rows, "@<TRIPOS>SUBSTRUCTURE", "1 LIG 1", ""])

    def converted(path):
        inputs.append(path)
        atoms, bonds = _mol2(path)
        # The specified converter permutation is independent of the order in
        # which the hydrogen-addition tool delivered its molecule.
        names = [a[1] for a in _mol2(INPUT / "acetone.mol2")[0]]
        by_name = {a[1]: a for a in atoms}
        ids = {int(by_name[n][0]): i for i, n in enumerate(names, 1)}
        mixed = path.with_name("mixed.mol2")
        mixed.write_text("@<TRIPOS>MOLECULE\nLIG\n10 9 1 0 0\nSMALL\nNO_CHARGES\n"
                         "@<TRIPOS>ATOM\n" + "\n".join(
                             " ".join([str(i), *by_name[n][1:]]) for i, n in enumerate(names, 1)) +
                         "\n@<TRIPOS>BOND\n" + "\n".join(
                             f"{i} {ids[int(a)]} {ids[int(b)]} {kind}" for i, a, b, kind in bonds) +
                         "\n@<TRIPOS>SUBSTRUCTURE\n1 LIG 1\n")
        return _ligand_outputs(mixed, shift=.4 if mode in {"graph", "incomplete"} else 0)

    def process(engine, argv, cwd, stdin, env, timeout):
        if engine == "obabel":
            (cwd / argv[argv.index("-O") + 1]).write_text(bonded_input(argv, cwd))
            return Completed(list(argv), 0, "", "")
        if engine == "acpype":
            path = cwd / argv[argv.index("-i") + 1]
            stub.answer("acpype", writes=converted(path))
        return stub(engine, argv, cwd, stdin, env, timeout)

    ctx.process = process
    made = _call(ctx, "ligand_parametrize", structure=source, name="LIG", net_charge=0,
                 **({} if source.endswith(".mol2") else {"smiles": "CC(=O)C"}),
                 charge_method="gas", atom_types="gaff2",
                 walltime_min=ctx.config.session.max_minutes + 1 if booked else 1)
    if booked:
        from myrmidon.execution.jobs import existing_jobstore
        from myrmidon.execution.simulated import SimulatedBackend

        job = existing_jobstore(ctx.workspace).get(made.job_id)
        cwd = Path(job.spec.cwd)
        path = cwd / job.spec.argv[job.spec.argv.index("-i") + 1]

        def writer(spec, outcome):
            for name, contents in converted(path).items():
                written = cwd / name
                written.parent.mkdir(parents=True, exist_ok=True)
                written.write_text(contents)
            return 0

        ctx.backend = SimulatedBackend(writers=[writer])
        made = wait_for(ctx, made.job_id)
        assert made.ok, made.model_dump()
    ctx.process = stub
    if mode == "incomplete":
        path, = inputs
        header, bonds = path.read_text().split("@<TRIPOS>BOND\n", 1)
        path.write_text(header + "@<TRIPOS>BOND\n" + bonds.split("\n", 1)[1])
    return made


# Step 3: topology rows and coordinate rows are independently bound to the
# same bonded MOL2; the two methyl carbons are deliberately reversed.
@pytest.mark.xfail(strict=True, reason="Step 3: extracted copy rows are not queryable")
def test_step3_selection_copy(ws_ctx, monkeypatch):
    source, selection, ligand = _select_copy(ws_ctx, monkeypatch)
    again = _reopen(ws_ctx)
    for atom, row in (("C1", 1), ("C3", 4)):
        _supplied(again, selection, ligand, f"LIG#1 {atom}", source, row, 40 + row)


@pytest.mark.parametrize("booked", [False, True], ids=["immediate", "collected"])
@pytest.mark.xfail(strict=True, reason="Step 3: parametrised ligand origins are missing")
def test_step3_reordered_ligand(ws_ctx, monkeypatch, booked):
    source, _, ligand = _select_copy(ws_ctx, monkeypatch)
    made = _parameterize(ws_ctx, ligand, booked=booked)
    again = _reopen(ws_ctx)
    gro, itp = (_artifact(made, role) for role in ("structure", "itp"))
    rows = ws_ctx.workspace.resolve(gro).read_text().splitlines()[2:-1]
    assert [rows[i-1][10:15].strip() for i in (6, 8)] == ["C3", "C1"]
    atom_table = ws_ctx.workspace.resolve(itp).read_text().split("[ atoms ]")[1].split("[")[0]
    names = {int(r.split()[0]): r.split()[4] for r in atom_table.splitlines()
             if r.strip() and not r.lstrip().startswith(";")}
    assert [names[i] for i in (6, 8)] == ["C3", "C1"]
    for output in (gro, itp):
        for atom, row in (("C3", 4), ("C1", 1)):
            _supplied(again, made, output, f"LIG#1 {atom}", source, row, 40 + row)
    for i in range(1, 7):
        answer = _origin(again, f"LIG#1 H{i}", product=made, output=_structure(made))
        assert answer["status"] == "created"
        origin, = answer["origins"]
        assert origin["ordinal"] >= 1 and origin["output"]
        assert again.workspace.ledger.get(origin["event"]).tool == "ligand_parametrize"
        assert "serial" not in origin


@pytest.mark.parametrize("mode", [
    pytest.param("graph", id="symmetric", marks=pytest.mark.xfail(
        strict=True, reason="Step 3: preserved graph ancestry is missing")),
    pytest.param("incomplete", id="missing-bond"),
])
def test_step3_graph_only(ws_ctx, monkeypatch, mode):
    source, _, ligand = _select_copy(ws_ctx, monkeypatch)
    made = _parameterize(ws_ctx, ligand, mode=mode)
    again = _reopen(ws_ctx)
    for atom in ("C1", "C3"):
        result = _origin(again, f"LIG#1 {atom}", product=made, output=_structure(made))
        if mode == "graph":
            _ambiguous(result, {41, 44})
        else:
            _unknown(result, "ligand_parametrize")
    if mode == "graph":
        _supplied(again, made, _structure(made), "LIG#1 C2", source, 2, 42)


@pytest.mark.xfail(strict=True, reason="Step 3: supplied MOL2 origin is missing")
def test_step3_independent_mol2(ws_ctx):
    source = _copy(ws_ctx, "acetone.mol2")
    made = _parameterize(ws_ctx, source.name)
    answer = _supplied(_reopen(ws_ctx), made, _structure(made), "LIG#1 C1", source, 3)
    assert "serial" not in answer


@pytest.mark.parametrize("name,row", [("ethanol.mol2", 6), ("acetone.mol2", 3)],
                         ids=["real-nonsorted", "real-symmetric"])
@pytest.mark.xfail(strict=True, reason="Step 3: real ACPYPE output has no supplied origin")
def test_step3_real_parametrisation(ws_ctx, discovered, name, row):
    import subprocess

    # Run the actual parametriser on the untouched MOL2, even if the study's
    # import path does not yet support a bonded MOL2 as a supplied starting file.
    _real(ws_ctx, discovered, "acpype")
    source = _copy(ws_ctx, name)
    result = subprocess.run([ws_ctx.engines["acpype"].path, "-i", str(source), "-b", "probe",
                             "-c", "gas", "-a", "gaff2", "-n", "0", "-o", "gmx"],
                            cwd=ws_ctx.workspace.root, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert (ws_ctx.workspace.root / "probe.acpype" / "probe_GMX.gro").is_file()
    made = _call(ws_ctx, "ligand_parametrize", structure=source.name, name="LIG", net_charge=0,
                 charge_method="gas", atom_types="gaff2", walltime_min=1)
    _supplied(_reopen(ws_ctx), made, _structure(made), "LIG#1 C1", source, row)


def _assembly(ctx, receptor, ligand, pose=None):
    return _call(ctx, "complex_assemble", structure=_structure(receptor),
                 topology=_artifact(receptor, "topology"), ligands=[{
                     "structure": pose or _structure(ligand), "itp": _artifact(ligand, "itp")}])


# Step 4: query the pinned run, including opaque sets and broken links, after
# producing byte-identical products in another event.
@pytest.mark.parametrize("kind", ["exact", "opaque", "gap"], ids=["exact", "opaque", "gap"])
def test_step4_pinned_oxygen(ws_ctx, origin_selections, kind):
    builds = [_origin_build(ws_ctx, sel, oxygen, opaque=kind == "opaque")
              for sel, oxygen in zip(origin_selections, ("OE2", "OE1"), strict=True)]
    _approve_origin_runs(ws_ctx, builds)
    runs = [_origin_run(ws_ctx, built) for built in builds]
    duplicate = _origin_build(ws_ctx, origin_selections[0], "OE2", opaque=kind == "opaque")
    if kind == "gap":
        _mapping(ws_ctx, origin_selections[0], _structure(origin_selections[0])).unlink()
    again = _reopen(ws_ctx)
    before = _origin_read_state(again) if kind != "gap" else None
    for i, (_, job, _) in enumerate(runs):
        run = f"md@{job.provenance_id}"
        answer = _origin(again, OXYGENS[0], run=run)
        assert all(hop["event"] != duplicate.provenance_id for hop in answer["evidence"])
        if kind == "opaque":
            for name in OXYGENS:
                _ambiguous(_origin(again, name, run=run), {276, 277})
        elif kind == "gap" and i == 0:
            _unknown(answer, "structure_select")
            _unknown(_origin(again, WATER, run=run), "structure_select")
            continue
        else:
            _exact(again, answer, _deposit_rows()[0][2 - i], builds[i].provenance_id,
                   job.provenance_id)
        _exact(again, _origin(again, WATER, run=run), _deposit_rows()[0][3], job.provenance_id)
    if before is not None:
        assert _origin_read_state(again) == before



def test_step4_truncated_candidate_set(ws_ctx, origin_selections):
    from tests.conftest import EngineStub

    class TruncatedIndex(EngineStub):
        def __call__(self, engine, argv, cwd, stdin, env, timeout):
            result = super().__call__(engine, argv, cwd, stdin, env, timeout)
            if argv[1] == "pdb2gmx" and "-n" in argv:
                path = cwd / argv[argv.index("-n") + 1]
                path.write_text(path.read_text().replace("[ prot_sort_source_2 ]\n2 3",
                                                         "[ prot_sort_source_2 ]\n2"))
            return result

    ws_ctx.process = TruncatedIndex()
    made = _origin_build(ws_ctx, origin_selections[0], "OE2", opaque=True)
    again = _reopen(ws_ctx)
    for atom in OXYGENS:
        _unknown(_origin(again, atom, product=made, output=_structure(made)), "system_build")


@pytest.mark.parametrize("mode", ["position", "graph"], ids=["methyl-rows", "methyl-set"])
@pytest.mark.xfail(strict=True, reason="Step 4: ligand origins are lost through assembly")
def test_step4_mixed_assembly(ws_ctx, origin_selections, monkeypatch, mode):
    protein = _origin_build(ws_ctx, origin_selections[0], "OE2")
    source, _, ligand = _select_copy(ws_ctx, monkeypatch)
    par = _parameterize(ws_ctx, ligand, mode=mode)
    assembled = _assembly(ws_ctx, protein, par)
    # The simulated compiler expands the same topology the assembly actually
    # wrote, so the pinned run includes the ligand, protein and original water.
    from types import SimpleNamespace

    ws = ws_ctx.workspace
    structure, topology = _structure(assembled), _artifact(assembled, "topology")
    expanded = ws.resolve(topology).read_text()
    for line in expanded.splitlines():
        if line.startswith("#include"):
            included = ws.resolve(topology).parent / line.split('"')[1]
            expanded = expanded.replace(line, included.read_text())
    ws_ctx.process.answer("gromacs", "grompp", writes={
        "-o": "compiled\n", "-pp": expanded,
        "-po": FIXTURES / "gromacs" / "mdout_2021.6_defaults.mdp"})
    pinned = SimpleNamespace(structure=structure, topology=topology)
    _approve_origin_runs(ws_ctx, [pinned])
    _, job, _ = _origin_run(ws_ctx, pinned)
    again = _reopen(ws_ctx)
    run = f"md@{job.provenance_id}"
    _exact(again, _origin(again, WATER, run=run), _deposit_rows()[0][3],
           protein.provenance_id, assembled.provenance_id, job.provenance_id)
    for atom, row in (("C1", 1), ("C3", 4)):
        answers = [_origin(again, f"LIG#1 {atom}", product=assembled, output=structure),
                   _origin(again, f"LIG#1 {atom}", run=run)]
        for answer in answers:
            if mode == "graph":
                _ambiguous(answer, {41, 44})
            else:
                _exact(again, answer, {"sha256": _sha(source), "row": row, "serial": 40 + row},
                       par.provenance_id, assembled.provenance_id)



@pytest.mark.xfail(strict=True, reason="Step 4: real protein ancestry is lost through assembly")
def test_step4_real_assembly(ws_ctx, discovered, monkeypatch):
    source, protein = _real_protein(ws_ctx, discovered, combined=True)
    from tests.conftest import EngineStub

    ws_ctx.process = EngineStub()
    _, _, ligand = _select_copy(ws_ctx, monkeypatch)
    par = _parameterize(ws_ctx, ligand)
    output = _assembly(ws_ctx, protein, par)
    _supplied(_reopen(ws_ctx), output, _structure(output), "protein A:1 N", source, 1, 1)


def _aspect(ctx, product, output, atom, origin):
    result = _call(ctx, "study_ledger", what="atom_origin", event=product.provenance_id,
                   output=output, atom=atom, origin=origin)
    data = delivery_view(result)["data"]
    assert data["evidence"]
    return data


def _placed(ctx, monkeypatch, protein):
    source, _, ligand = _select_copy(ctx, monkeypatch)
    par = _parameterize(ctx, ligand)
    pose, _, selected = _select_copy(ctx, monkeypatch, "pose.pdb")
    return source, pose, par, _assembly(ctx, protein, par, selected)


# Step 5: parameter and position roots can be different files and rows.
@pytest.mark.xfail(strict=True, reason="Step 5: position and parameter origins are missing")
def test_step5_placed_origins(ws_ctx, origin_selections, monkeypatch):
    protein = _origin_build(ws_ctx, origin_selections[0], "OE2")
    source, pose, par, made = _placed(ws_ctx, monkeypatch, protein)
    again = _reopen(ws_ctx)
    output = _structure(made)
    for aspect, root, row, serial in (("position", pose, 4, 84), ("parameter", source, 1, 41)):
        _exact(again, _aspect(again, made, output, "LIG#1 C1", aspect),
               {"sha256": _sha(root), "row": row, "serial": serial}, made.provenance_id)
    assert _aspect(again, made, output, "LIG#1 H1", "position")["status"] == "created"
    assert par.provenance_id in {hop["event"] for hop in
           _aspect(again, made, output, "LIG#1 C1", "parameter")["evidence"]}


@pytest.mark.xfail(strict=True, reason="Step 5: placed position origin is missing")
def test_step5_real_placement(ws_ctx, discovered, monkeypatch):
    # Real protein build before the real assembly/placement writer, with local ligand data.
    _, protein = _real_protein(ws_ctx, discovered, combined=True)
    from tests.conftest import EngineStub

    ws_ctx.process = EngineStub()
    _, pose, _, made = _placed(ws_ctx, monkeypatch, protein)
    again = _reopen(ws_ctx)
    _exact(again, _aspect(again, made, _structure(made), "LIG#1 C1", "position"),
           {"sha256": _sha(pose), "row": 4, "serial": 84}, made.provenance_id)


def _assessment(ctx, monkeypatch, *, external="copy", real=False):
    import numpy as np
    from tests.unit.analysis.test_poses import write_map
    from tests.unit.workflows.test_ligand_placement import _fitted_as_given

    from myrmidon.workflows.ligand_placement import assessment

    pose, _, selected = _select_copy(ctx, monkeypatch, "pose.pdb")
    source, _, reference = _select_copy(ctx, monkeypatch)
    rows = [r for r in pose.read_text().splitlines() if r.startswith("HETATM")]
    xyz = np.array([[float(r[k:k+8]) for k in (30, 38, 46)] for r in rows])
    work = write_map(ctx.workspace.root / "work.mrc", list(xyz), origin=(8, 0, 0))
    receptor = ctx.workspace.root / "receptor.pdb"
    receptor.write_bytes((FIXTURES / "1l2y_model1.pdb").read_bytes())
    if not real:
        fit = _fitted_as_given([])

        def process(engine, argv, cwd, stdin, env, timeout):
            result = fit(engine, argv, cwd, stdin, env, timeout)
            if external == "reordered":
                for line in Path(argv[-1]).read_text().splitlines():
                    if line.startswith("save "):
                        path = Path(line.split()[1])
                        text = path.read_text().splitlines()
                        atoms = [r for r in text if r.startswith(("ATOM", "HETATM"))]
                        path.write_text("\n".join([
                            r[:6] + f"{i+100:5d}" + r[11:] for i, r in enumerate(atoms)
                        ] + ["END", ""]))
            return result

        ctx.process = process
    request = assessment.AssessmentRequest(
        receptor=receptor.name, receptor_source=receptor.name, candidates={"a": reference,
        "b": selected}, work_map=ctx.workspace.relpath(work), resolution_a="nyquist",
        smiles="CC(=O)C", mask_padding_nm=.3, rotations_deg=[90], flips=False,
        translations_nm=[.2], cluster_rmsd_nm=.001)
    result = assessment.assess(ctx, request)
    assert result.ok, result.model_dump()
    record = json.loads(ctx.workspace.resolve(result.artifacts[0].path).read_text())
    return pose, result, record


def test_step5_unverified_fit(ws_ctx, monkeypatch):
    _, made, record = _assessment(ws_ctx, monkeypatch, external="reordered")
    output = record["placement"]["fitted"]["b"]["path"]
    _unknown(_aspect(_reopen(ws_ctx), made, output, "LIG#1 C1", "position"),
             "ligand_placement_assessment")


# Step 6: each written rigid transform is tied to its own candidate.
def _decoys(ctx, monkeypatch, *, broken=False, real=False):
    pose, made, record = _assessment(ctx, monkeypatch, real=real)
    fitted = record["placement"]["fitted"]
    names = [name for name, parent in record["decoys"]["of"].items()
             if parent["candidate"] == "b"]
    assert len(names) >= 2
    outputs = [fitted[name]["path"] for name in names[:2]]
    assert (ctx.workspace.resolve(outputs[0]).read_bytes() !=
            ctx.workspace.resolve(outputs[1]).read_bytes())
    if broken:
        # Damage just one written endpoint. The sibling still has its own witness.
        path = ctx.workspace.resolve(outputs[0])
        path.write_bytes(path.read_bytes() + b"\n")
    again = _reopen(ctx)
    for index, output in enumerate(outputs):
        answer = _aspect(again, made, output, "LIG#1 C1", "position")
        if broken and index == 0:
            _unknown(answer, "ligand_placement_assessment")
        else:
            _exact(again, answer, {"sha256": _sha(pose), "row": 4, "serial": 84},
                   made.provenance_id)


@pytest.mark.parametrize("broken", [False, True], ids=["both", "one-gap"])
@pytest.mark.xfail(strict=True, reason="Step 6: decoy origins are missing")
def test_step6_decoys(ws_ctx, monkeypatch, broken):
    _decoys(ws_ctx, monkeypatch, broken=broken)


@pytest.mark.xfail(strict=True, reason="Step 6: real fitted decoy origins are missing")
def test_step6_real_decoys(ws_ctx, discovered, monkeypatch):
    _real_protein(ws_ctx, discovered)
    _real(ws_ctx, discovered, "chimerax")
    _decoys(ws_ctx, monkeypatch, real=True)


# Cross-cutting constraints checked at the first step where they apply.
def test_step1_legacy_bytes(ws_ctx, legacy_origin_records):
    from myrmidon.core.contracts import AtomMapping
    from myrmidon.core.manifest import read_manifest

    before = legacy_origin_records
    from myrmidon.core.workspace import Workspace

    again = _fresh_context(ws_ctx)
    again.workspace = Workspace.open(ws_ctx.workspace.root)
    path = again.workspace.root / "legacy_manifest.json"
    payload = json.loads(before[path])
    expected = payload.pop("digest")
    assert hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
                          ).hexdigest() == expected
    manifest = read_manifest(path)
    assert manifest.digest == expected
    AtomMapping.read(again.workspace.root / "legacy_mapping.json",
                     manifest.solvent_replacement.mapping.sha256)
    _unknown(_origin(again, OXYGENS[0], run="md@ev-old-run"), "stage_run")
    assert {path: path.read_bytes() for path in before} == before


def test_step1_storage(ws_ctx):
    sizes = []
    for count in (1, 10):
        if count == 10:
            _call(ws_ctx, "study_create", name="large", description="Repeated solvent")
        made, _, _ = _water_replay(ws_ctx, combined=True, ionize=True, scale=count)
        sizes.append(_storage_bytes(ws_ctx, made))
    assert sizes[0] <= 16 * 1024 and sizes[1] - sizes[0] <= 512, sizes


def test_step4_default_delivery_and_integrity(ws_ctx, origin_selections):
    from myrmidon.core.observation import delivered_text

    selected = origin_selections[0]
    made = _origin_build(ws_ctx, selected, "OE2")
    mapping = _mapping(ws_ctx, made, _structure(made))
    for product in (made, _call(ws_ctx, "study_open"), _call(ws_ctx, "study_status")):
        delivered = delivered_text(delivery_view(product))
        assert ws_ctx.workspace.relpath(mapping) not in delivered and _sha(mapping) not in delivered
    from myrmidon.core import mandate as mandates

    _approve_origin_runs(ws_ctx, [made])
    _call(ws_ctx, "stage_prepare", stage="md")
    approval = mandates.read_mandate(ws_ctx.workspace).digest
    products = [ws_ctx.workspace.resolve(path) for path in (made.structure, made.topology)]
    scientific_bytes = [path.read_bytes() for path in products]
    ws_ctx.person = None

    def decisions():
        return [REGISTRY.call("stage_run", ws_ctx, {"stage": "md", "cores": 2,
                              "walltime_min": minutes, "preview": True}).ok
                for minutes in (1, 150001)]

    assert decisions() == [True, False]
    mapping.write_bytes(mapping.read_bytes() + b"\n")
    _unknown(_origin(_reopen(ws_ctx), OXYGENS[0], product=made, output=_structure(made)),
             "system_build")
    assert decisions() == [True, False]
    _, job, _ = _origin_run(ws_ctx, made)
    assert job.core_h_estimate == .034
    assert approval == mandates.read_mandate(ws_ctx.workspace).digest
    assert scientific_bytes == [path.read_bytes() for path in products]


def test_step4_sealed_alias(ws_ctx, origin_selections, monkeypatch):
    selected = origin_selections[0]
    source = ws_ctx.workspace.root / "deposit.pdb"
    hidden = source.with_name("sealed.pdb")
    source.rename(hidden)
    source.symlink_to(hidden)
    ws_ctx.workspace.restrict_access((hidden.name,), blinded=False)
    import io

    original = io.open

    def guarded(path, *args, **kwargs):
        assert not isinstance(path, (str, Path)) or Path(path).resolve() != hidden
        return original(path, *args, **kwargs)

    monkeypatch.setattr(io, "open", guarded)
    result = REGISTRY.call("study_ledger", ws_ctx, {"what": "atom_origin", "atom": "A:GLH35.OE2",
                           "event": selected.provenance_id, "output": _structure(selected)})
    assert not result.ok and result.error.code == "FILE_SEALED"


def test_step3_protonation_refusal(ws_ctx):
    source = ws_ctx.workspace.root / "ligand.pdb"
    shutil.copyfile(FIXTURES / "ligand" / "jz4_deposit.pdb", source)
    result = REGISTRY.call("ligand_parametrize", ws_ctx, {"structure": source.name,
                           "net_charge": 0, "smiles": "CCCc1ccccc1[O-]", "charge_method": "gas",
                           "atom_types": "gaff2"})
    assert not result.ok
    assert any(f.id == "LIGAND_CHARGE_NOT_THE_STATES" for f in result.findings)
    assert not ws_ctx.process.calls


@pytest.mark.xfail(strict=True, reason="Step 4: map check time is not recorded")
def test_step4_write_and_lookup_measurement(ws_ctx, record_property):
    from tests.conftest import EngineStub

    class WrappedGRO(EngineStub):
        def __call__(self, engine, argv, cwd, stdin, env, timeout):
            result = super().__call__(engine, argv, cwd, stdin, env, timeout)
            if argv[1] in ("solvate", "genion"):
                path = cwd / argv[argv.index("-o") + 1]
                lines = path.read_text().splitlines()
                rows = []
                for i, line in enumerate(lines[2:-1], 1):
                    # GRO's five-digit residue and atom IDs wrap. The repeated
                    # solvent replay is otherwise unchanged, even past 100,000.
                    atom_width = max(5, len(str(i)))
                    resid = (i - 11) // 3 + 2 if i > 10 else 1
                    resid_width = max(5, len(str(resid)))
                    rows.append(f"{resid % 100000:5d}" + line[resid_width:resid_width + 10]
                                + f"{i % 100000:5d}" + line[resid_width + 10 + atom_width:])
                path.write_text("\n".join([*lines[:2], *rows, lines[-1], ""]))
            return result

    ws_ctx.process = WrappedGRO()
    made, _, output = _water_replay(ws_ctx, combined=True, ionize=True, scale=507)
    event = ws_ctx.workspace.ledger.get(made.provenance_id)
    assert len(ws_ctx.workspace.resolve(output).read_text().splitlines()[2:-1]) >= 500_000
    again = _reopen(ws_ctx)
    start = time.perf_counter()
    answer = _origin(again, "SOL#329 OW", product=made, output=output)
    record_property("lookup_seconds", time.perf_counter() - start)
    record_property("added_bytes", _storage_bytes(ws_ctx, made))
    assert answer["status"] == "created"
    for layout in event.layouts:
        if layout.get("mapping"):
            assert layout["check_seconds"] >= 0
