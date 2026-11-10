from dataclasses import replace
from pathlib import Path

from tests.conftest import planted_system

from myrmidon.engines.facts import system_manifest
from myrmidon.engines.gromacs.manifest import _restraints, read_templates

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def test_the_restraints_grompp_inlined_under_posres_are_the_heavy_atoms_pdb2gmx_chose():
    text = (GMX / "grompp_pp_trpcage_posres.top").read_text()
    heavy = {i + 1 for i, atom in enumerate(read_templates(text)["Protein_chain_A"])
             if not atom.name.startswith("H")}
    assert {i for i, _ in _restraints(text)["Protein_chain_A"]} == heavy


def _system(ctx):
    files = planted_system(ctx)
    return {kind: ctx.workspace.resolve(path) for kind, path in files.items()}


def test_a_manifest_is_reused_while_every_file_it_was_read_from_holds(ws_ctx, engine):
    ctx = replace(ws_ctx, process=engine)
    files = _system(ctx)
    first = system_manifest(ctx, files)
    assert (first.status, system_manifest(ctx, files).digest, engine.calls) == (
        "resolved", first.digest, [])


def test_a_manifest_is_read_again_when_a_file_it_was_read_from_changes(ws_ctx, engine):
    ctx = replace(ws_ctx, process=engine)
    files = _system(ctx)
    files["topology"].write_text(files["topology"].read_text().replace("0.5", "0.4", 1))
    engine.answer("gromacs", "grompp", returncode=1,
                  stderr=(GMX / "grompp_include_missing.err").read_text())
    again = system_manifest(ctx, files)
    assert (again.status, len(engine.argv("gromacs", "grompp"))) == ("unresolved", 1)
