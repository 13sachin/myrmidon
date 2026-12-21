"""Cross-check atom records at the boundaries of molecular file conversions."""

from itertools import permutations, product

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


def test_export_symmetries(tmp_path):
    source = witness.INPUT / "acetone.mol2"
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
            candidates = _export_rows(mol, path, itp)
            for i, label in enumerate(labels):
                original = 10 - i
                assert original in candidates[i], exchange
                if exchange.get(label, label) != label:
                    assert len(candidates[i]) > 1
                if label in ("C1", "C3") and left != methyl[0]:
                    assert candidates[i] == [3, 5]
