"""Cross-check atom records at the boundaries of molecular file conversions."""

from itertools import permutations, product

import pytest
from tests.workflow import test_atom_witness as witness
from tests.workflow.test_atom_witness import discovered as discovered

from myrmidon.engines.gromacs.ligand import _export_rows
from myrmidon.engines.structure.protonation import read_bonded


def _charge(ctx, path):
    return witness._call(ctx, "ligand_parametrize", structure=ctx.workspace.relpath(path),
                         name="LIG", net_charge=0, charge_method="gas", atom_types="gaff2",
                         walltime_min=1)


def test_lone_pair(ws_ctx, discovered):
    witness._real(ws_ctx, discovered, "acpype")
    path = witness._copy(ws_ctx, "acetone.mol2")
    lines = path.read_text().replace("10 9 1", "11 9 1").splitlines()
    start, stop = lines.index("@<TRIPOS>ATOM") + 1, lines.index("@<TRIPOS>BOND")
    for i in range(start, stop):
        lines[i] = f"{i-start+2} " + lines[i].split(" ", 1)[1]
    for i in range(stop + 1, stop + 10):
        bond, a, b, order = lines[i].split()
        lines[i] = f"{bond} {int(a)+1} {int(b)+1} {order}"
    lines.insert(start, "1 LP1 15.0 12.0 10.1 LP 1 LIG 0.0000")
    path.write_text("\n".join(lines) + "\n")
    made = _charge(ws_ctx, path)
    again = witness._reopen(ws_ctx)
    for role, name, aspect in (("structure", "C1", "position"), ("itp", "O1", "parameter")):
        result = witness._aspect(again, made, witness._artifact(made, role), "LIG#1 " + name,
                                 aspect)
        assert result["status"] == "unknown"
    assert not any(a.role == "atom_mapping" for a in made.artifacts)


@pytest.mark.parametrize("overlap", [False, True])
def test_export_symmetries(tmp_path, overlap):
    source = witness.INPUT / "acetone.mol2"
    if overlap:
        # Two hydrogens occupy one position. Other rows still expose an exchange.
        text = source.read_text().replace("16.1993 8.7781 9.9828", "16.7726 10.0845 8.8801")
        source = tmp_path / source.name
        source.write_text(text)
    mol = read_bonded(source)
    gro, itp, *_ = witness._ligand_outputs(source).values()
    lines = gro.splitlines()
    path = tmp_path / "export.gro"
    labels = [r[10:15].strip() for r in lines[2:-1]]
    positions = {r[10:15].strip(): r[20:] for r in lines[2:-1]}
    methyl = ("C1", "H1", "H2", "H3"), ("C3", "H4", "H5", "H6")
    # Two carbon assignments times both independent permutations of the three H.
    for left, right in permutations(reversed(methyl)):
        for first, second in product(permutations(left[1:]), permutations(right[1:])):
            exchange = dict(zip(methyl[0] + methyl[1],
                                (left[0], *first, right[0], *second), strict=True))
            rows = [r[:20] + positions[exchange.get(n, n)] for r, n in
                    zip(lines[2:-1], labels, strict=True)]
            path.write_text("\n".join([*lines[:2], *rows, lines[-1], ""]))
            candidates = _export_rows(mol, path, itp, parameters=True)
            for i, label in enumerate(labels):
                original = 10 - i
                assert original in candidates[i], exchange
                if exchange.get(label, label) != label:
                    assert len(candidates[i]) > 1
                if label in ("C1", "C3") and left != methyl[0]:
                    assert candidates[i] == [3, 5]


@pytest.mark.parametrize("exchange", [False, True])
def test_methyl_exchange_origin(ws_ctx, monkeypatch, exchange):
    source = witness._copy(ws_ctx, "acetone.mol2")
    export = witness._ligand_outputs

    def exchanged(*args, **kwargs):
        files = export(*args, **kwargs)
        path = next(name for name in files if name.endswith(".gro"))
        lines = files[path].splitlines()
        positions = {r[10:15].strip(): r[20:] for r in lines[2:-1]}
        for a, b in (("C1", "C3"), ("H1", "H4"), ("H2", "H5"), ("H3", "H6")):
            positions[a], positions[b] = positions[b], positions[a]
        lines[2:-1] = [r[:20] + positions[r[10:15].strip()] for r in lines[2:-1]]
        files[path] = "\n".join([*lines, ""])
        return files

    if exchange:
        monkeypatch.setattr(witness, "_ligand_outputs", exchanged)
    made = witness._parameterize(ws_ctx, source.name)
    again = witness._reopen(ws_ctx)
    for atom, row in (("LIG#1 C1", 3), ("LIG#1 C3", 5)):
        answer = witness._origin(again, atom, product=made, output=witness._structure(made))
        if exchange and answer["status"] == "unknown":
            assert not answer["origins"]
            continue
        assert answer["status"] == ("ambiguous" if exchange else "exact")
        assert sorted(o["row"] for o in answer["origins"]) == ([3, 5] if exchange else [row])
        assert all(o["sha256"] == witness._sha(source) for o in answer["origins"])


def test_intermediate(ws_ctx, discovered):
    witness._real(ws_ctx, discovered, "acpype")
    first = _charge(ws_ctx, witness._copy(ws_ctx, "acetone.mol2"))
    ws = ws_ctx.workspace
    intermediate = ws.resolve(witness._artifact(first, "bonded_structure")).with_suffix(".sdf")
    assert ws.ledger.last_output(ws.relpath(intermediate)).sha256 == witness._sha(intermediate)
    second = _charge(ws_ctx, intermediate)
    result = witness._origin(witness._reopen(ws_ctx), "LIG#1 C1", product=second,
                             output=witness._structure(second))
    assert result["status"] == "unknown"


def test_topology_pair(ws_ctx, discovered):
    witness._real(ws_ctx, discovered, "acpype")
    witness._real(ws_ctx, discovered, "gromacs")
    first = witness._copy(ws_ctx, "acetone.mol2")
    other = first.with_name("translated.mol2")
    lines = first.read_text().splitlines()
    for i in range(lines.index("@<TRIPOS>ATOM") + 1, lines.index("@<TRIPOS>BOND")):
        fields = lines[i].split()
        fields[2] = f"{float(fields[2])+2:.4f}"
        lines[i] = " ".join(fields)
    other.write_text("\n".join(lines) + "\n")
    a, b = _charge(ws_ctx, first), _charge(ws_ctx, other)
    for topology, expected in ((b, "unknown"), (a, "exact")):
        made = witness._call(ws_ctx, "system_build", structure=witness._structure(a),
                             topology=witness._artifact(topology, "topology"),
                             box_type="cubic", distance_nm=1.2, solvate=False, neutralize=False)
        again = witness._reopen(ws_ctx)
        witness._supplied(again, made, made.structure, "LIG#1 C1", first, 3)
        answer = witness._aspect(again, made, made.structure, "LIG#1 C1", "parameter")
        assert answer["status"] == expected
