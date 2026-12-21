"""Reorder records must cover the atoms emitted by each conversion."""

import pytest
from tests.workflow import test_atom_witness as witness
from tests.workflow.test_atom_witness import discovered as discovered


def _peptide():
    return (witness.INPUT / "peptide.pdb").read_text().replace(" HB2", " HB1").replace(
        " HB3", " HB2")


def _convert(ctx, path, ignore=False):
    return witness._call(ctx, "gmx_pdb2gmx", structure=path.name, forcefield="amber99sb-ildn",
                         water="tip3p", ignore_hydrogens=ignore, output_prefix=path.stem)


@pytest.mark.parametrize("ignore", [False, True])
def test_chain_indices(ws_ctx, discovered, ignore):
    witness._real(ws_ctx, discovered, "gromacs")
    path = ws_ctx.workspace.root / "chains.pdb"
    rows = [r for r in _peptide().splitlines() if r.startswith("ATOM")]
    # Use different input orders so reusing either chain's local index fails.
    other = [r[:6] + f"{int(r[6:11])+50:5d}" + r[11:21] + "B" + r[22:30]
             + f"{float(r[30:38])+25:8.3f}" + r[38:] for r in rows]
    other[0], other[2] = other[2], other[0]
    path.write_text("\n".join([*rows, "TER", *other, "TER", "END", ""]))
    made = _convert(ws_ctx, path, ignore)
    again = witness._reopen(ws_ctx)
    for chain, row in (("A", 1), ("B", 38)):
        witness._supplied(again, made, witness._structure(made), f"protein {chain}:1 CA",
                          path, row)


def test_partial_hydrogens(ws_ctx, discovered):
    witness._real(ws_ctx, discovered, "gromacs")
    path = ws_ctx.workspace.root / "partial.pdb"
    path.write_text("\n".join(r for r in _peptide().splitlines() if r[12:16].strip() != "H2")
                    + "\n")
    made = _convert(ws_ctx, path)
    again = witness._reopen(ws_ctx)
    output = witness._structure(made)
    witness._supplied(again, made, output, "protein A:1 H1", path, 2)
    witness._created(witness._origin(again, "protein A:1 H2", product=made, output=output),
                     made.provenance_id)


def test_rebuilt_hydrogen(ws_ctx, discovered):
    witness._real(ws_ctx, discovered, "gromacs")
    path = ws_ctx.workspace.root / "original.pdb"
    path.write_text(_peptide())
    reference = _convert(ws_ctx, path, True)
    ws = ws_ctx.workspace

    def position(made):
        row = ws.resolve(witness._structure(made)).read_text().splitlines()[3]
        assert row[10:15].strip() == "H1"
        return tuple(float(row[k:k+8]) for k in (20, 28, 36))

    rebuilt = position(reference)
    for i, shift in enumerate((0., .1)):
        source = ws.root / f"input{i}.pdb"
        xyz = (rebuilt[0] + shift, *rebuilt[1:])
        lines = _peptide().splitlines()
        lines[2] = lines[2][:30] + "".join(f"{10*x:8.3f}" for x in xyz) + lines[2][54:]
        source.write_text("\n".join(lines) + "\n")
        kept = _convert(ws_ctx, source)
        assert position(kept) == pytest.approx(xyz)
        witness._supplied(witness._reopen(ws_ctx), kept, witness._structure(kept),
                          "protein A:1 H1", source, 2)
        source = source.with_name(f"ignored{i}.pdb")
        source.write_text("\n".join(lines) + "\n")
        ignored = _convert(ws_ctx, source, True)
        assert position(ignored) == rebuilt
        witness._created(witness._origin(witness._reopen(ws_ctx), "protein A:1 H1",
                                         product=ignored, output=witness._structure(ignored)),
                         ignored.provenance_id)


def test_final_fit_order(ws_ctx, monkeypatch):
    from myrmidon.workflows.ligand_placement import assessment

    write = assessment._write_pdb

    def reordered(path, *args):
        write(path, *args)
        if path.parent.name == "fitted" and path.stem == "b":
            rows = path.read_text().splitlines()
            rows[0], rows[3] = rows[3], rows[0]
            path.write_text("\n".join([*rows, ""]))

    monkeypatch.setattr(assessment, "_write_pdb", reordered)
    _, made, record = witness._assessment(ws_ctx, monkeypatch)
    output = record["placement"]["fitted"]["b"]["path"]
    answer = witness._aspect(witness._reopen(ws_ctx), made, output, "LIG#1 C1", "position")
    assert answer["status"] == "unknown"
