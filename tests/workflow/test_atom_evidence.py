"""Atom evidence must leave the prepared system, reuse and pricing unchanged."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from tests.workflow import test_atom_witness as witness

from myrmidon.core.manifest import manifest_location, read_manifest, write_atomically
from myrmidon.engines.facts import system_manifest
from myrmidon.engines.gromacs import ligand
from myrmidon.orchestration.position import preparation_spine
from myrmidon.orchestration.spec import _reused


def test_manifest_refresh(ws_ctx):
    source, top = witness._supplied_pair(ws_ctx)
    made = witness._call(ws_ctx, "system_build", structure=source.name, topology=top.name,
                         water="tip3p", solvate=False, neutralize=False)
    ws = ws_ctx.workspace
    files = {a.role: ws.resolve(a.path) for a in made.artifacts
             if a.role in ("topology", "structure", "index")}
    files.update(structure=ws.resolve(made.structure), topology=ws.resolve(made.topology))
    path = manifest_location(ws, files["topology"])
    index = files.pop("index")
    # Earlier manifests already pin maps, but have no chain field.
    legacy = system_manifest(ws_ctx, files)
    assert legacy.atom_mappings
    for component in legacy.components:
        component.chain = ""
    legacy = legacy.sealed()
    write_atomically(path, legacy)
    original = path.read_bytes()
    again = witness._reopen(ws_ctx)
    again.process = ws_ctx.process
    assert read_manifest(path).digest == legacy.digest
    for layout in (dict(files, index=index), files):
        refreshed = system_manifest(again, layout)
        assert refreshed.atom_mappings == legacy.atom_mappings
        assert refreshed.digest == refreshed.model_copy(update={
            "components": legacy.components}).payload_digest()
    assert path.read_bytes() == original


def test_reuse_without_evidence(ws_ctx):
    ws = ws_ctx.workspace
    made = witness._parameterize(ws_ctx, witness._copy(ws_ctx, "acetone.mol2").name)
    event = ws.ledger.get(made.provenance_id)
    ws.resolve(witness._artifact(made, "bonded_structure")).unlink()
    assert preparation_spine(ws, list(ws.ledger.events())).forms[0].state == "parametrised"
    assert _reused(ws, event.tool, event.params) == event.outputs
    ws.resolve(witness._structure(made)).unlink()
    assert _reused(ws, event.tool, event.params) is None


def test_charge_pace(ws_ctx, monkeypatch):
    clock = [0.]
    measured = []
    call, export = witness._call, ligand._record_export

    def charge(ctx, tool, **params):
        return call(ctx, tool, **dict(params, charge_method="bcc"))

    def check(*args):
        clock[0] += 2
        export(*args)

    monkeypatch.setattr(witness, "_call", charge)
    monkeypatch.setattr(ligand, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(ligand, "_record_export", check)
    monkeypatch.setattr(ligand, "record_charge_pace", lambda *args: measured.append(args[2]))
    witness._parameterize(ws_ctx, witness._copy(ws_ctx, "acetone.mol2").name)
    assert clock == [2.]
    assert measured == [0.]


def test_map_reads(ws_ctx, monkeypatch):
    reads = Counter()
    opened = Path.open

    def count(path, mode="r", *args, **kwargs):
        if "r" in mode and path.name.endswith(".atoms.json"):
            reads[path] += 1
        return opened(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", count)
    made, _, output = witness._water_replay(ws_ctx, combined=True, ionize=True)
    maps = {ws_ctx.workspace.resolve(a.path) for a in made.artifacts if a.role == "atom_mapping"}
    assert maps and reads == dict.fromkeys(maps, 1)
    again = witness._reopen(ws_ctx)
    reads.clear()
    assert witness._origin(again, "ACT#1 C1", product=made, output=output)["status"] == "exact"
    assert reads == dict.fromkeys(maps, 1)


def test_project_input(ws_ctx):
    source = Path.cwd() / "outside.mol2"
    source.write_bytes((witness.INPUT / "acetone.mol2").read_bytes())
    made = witness._parameterize(ws_ctx, str(source))
    answer = witness._call(witness._reopen(ws_ctx), "study_ledger", what="atom_origin",
                           event=made.provenance_id, output=witness._structure(made),
                           atom="LIG#1 C1")
    assert answer.status == "unknown"
    assert str(source) not in answer.model_dump_json()
    assert witness._sha(source) not in answer.model_dump_json()


def test_staged_include(ws_ctx):
    from tests.conftest import compiles

    from myrmidon.core.tool import REGISTRY

    source, top = witness._supplied_pair(ws_ctx)
    part = top.with_name("local.itp")
    part.write_bytes(top.read_bytes())
    top.write_text('#include "local.itp"\n')
    compiles(ws_ctx.process, part)
    made = witness._call(ws_ctx, "system_build", structure=source.name, topology=top.name,
                         water="tip3p", solvate=False, neutralize=False)
    again = witness._reopen(ws_ctx)
    ws = again.workspace
    staged = ws.resolve(made.topology).with_name(part.name)
    query = dict(what="atom_origin", atom="protein A:35 CD", event=made.provenance_id,
                 output=made.structure, origin="parameter")
    assert witness._call(again, "study_ledger", **query).status == "exact"
    staged.write_text(staged.read_text().replace("GLH CD", "GLH XX"))
    edited = REGISTRY.call("study_ledger", again, query)
    ws.restrict_access((ws.relpath(staged),), blinded=False)
    sealed = REGISTRY.call("study_ledger", again, query)
    assert edited.status == "unknown"
    assert sealed.status == "unknown"
    assert staged.name not in sealed.model_dump_json()
    assert witness._sha(part) not in sealed.model_dump_json()
