"""Atom identity across operations that read another operation's products."""

import pytest
from tests.workflow import test_stages as stages
from tests.workflow.test_stages import _call, _mapping, _origin, _structure
from tests.workflow.test_stages import origin_selections as origin_selections


def test_map_replacement(ws_ctx, origin_selections, monkeypatch):
    import json
    from contextlib import contextmanager
    from pathlib import Path

    selected = origin_selections[0]
    output = _structure(selected)
    path = _mapping(ws_ctx, selected, output)
    changed = json.loads(path.read_bytes())
    changed["targets"][0]["ranges"] = []
    changed["targets"][0]["exceptions"] = [[3, 2]]
    original = Path.open

    @contextmanager
    def replace_after_read(file, *args, **kwargs):
        with original(file, *args, **kwargs) as stream:
            yield stream
        with original(file, "w") as stream:
            json.dump(changed, stream)

    monkeypatch.setattr(Path, "open", lambda file, *a, **kw: (
        replace_after_read if file == path else original)(file, *a, **kw))
    answer = _origin(ws_ctx, "A:GLH35.OE2", product=selected, output=output)
    assert answer["origins"][0]["serial"] == 277
    assert _origin(ws_ctx, "A:GLH35.OE2", product=selected, output=output)["status"] == "unknown"


def test_atom_origin_in_scoped_lead_session(ws_ctx, origin_selections):
    from threading import Event

    from myrmidon.core.observation import delivery_view
    from myrmidon.core.workspace import Workspace
    from myrmidon.orchestration.conductor import assignment
    from myrmidon.server.tool_session import tool_session

    ws = ws_ctx.workspace
    other = Workspace.create(ws.root.parent / "other", "other", "Another study", origin=ws.origin)
    selected = origin_selections[0]
    output = _structure(selected)
    foreign = other.root / "selected.pdb"
    foreign.write_bytes(ws.resolve(output).read_bytes())
    args = dict(what="atom_origin", atom="A:GLH35.OE2", event=selected.provenance_id,
                output=output)
    work = assignment(ws_ctx, "lead", "setup", "", "", round=1, study_tokens=1000,
                      session_tokens=500, model_calls=3)
    with tool_session(ws_ctx, work, Event()) as request:
        obs = request.channel.call("study_ledger", args)
        assert obs.ok, obs
        data = delivery_view(obs)["data"]
        assert data["status"] == "exact" and data["origins"][0]["serial"] == 277
        for outside in ({"output": str(foreign)}, {"study": str(other.root)}):
            refused = request.channel.call("study_ledger", {**args, **outside})
            assert refused.error.code == "ASSIGNMENT_SCOPE"
    assert not list(other.ledger.events())


@pytest.mark.parametrize("dependency", ["alias", "ledger", "project"])
def test_protected_evidence(ws_ctx, origin_selections, tmp_path, dependency, monkeypatch):
    from pathlib import Path

    from myrmidon.core.access import SessionPolicy
    from myrmidon.core.tool import REGISTRY

    ws = ws_ctx.workspace
    selected = origin_selections[0]
    source = ws.root / "deposit.pdb"
    if dependency == "project":
        protected = tmp_path / "external.pdb"
        protected.write_bytes(source.read_bytes())
        ws_ctx.policy = SessionPolicy(study=ws.root, project=tmp_path)
        selected = _call(ws_ctx, "structure_select", structure=str(protected), chains=["A"],
                         build_missing_atoms=False)
        ws_ctx.policy = SessionPolicy(study=ws.root)
    else:
        protected = ws.ledger.path
        if dependency == "alias":
            protected = source.rename(ws.root / "withheld.pdb")
            source.symlink_to(protected)
        ws.restrict_access((ws.relpath(protected),), blinded=False)
    original = Path.open

    def guard(path, *args, **kwargs):
        assert path.resolve() != protected.resolve()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    result = REGISTRY.call("study_ledger", ws_ctx, dict(
        what="atom_origin", atom="A:GLU35.OE2" if dependency == "project" else "A:GLH35.OE2",
        event=selected.provenance_id, output=_structure(selected)))
    assert not result.ok and result.error.code in {"FILE_SEALED", "ACCESS_OUTSIDE_SESSION"}
    assert protected.name not in result.model_dump_json()


def test_rebox_map_staleness(ws_ctx):
    from myrmidon.orchestration.position import system_position

    product, _, old = stages._water_replay(ws_ctx, combined=True)
    fresh = _call(ws_ctx, "system_build", rebox_from=old, topology=product.topology,
                  box_type="cubic", distance_nm=1.2, water="spc", neutralize=False)
    ws = ws_ctx.workspace
    path = _mapping(ws_ctx, fresh, fresh.structure)
    ws.restrict_access((ws.relpath(path),), blinded=False)
    path.unlink()
    opened = _call(ws_ctx, "study_open", path=str(ws.root))
    assert path.name not in opened.model_dump_json()
    assert not system_position(ws, list(ws.ledger.events())).stale


@pytest.mark.parametrize("alias", [False, True])
def test_reselection(ws_ctx, origin_selections, alias):
    first = origin_selections[1]
    source = _structure(first)
    supplied = source
    if alias:
        supplied = "alias.pdb"
        (ws_ctx.workspace.root / supplied).symlink_to(source)
    second = _call(ws_ctx, "structure_select", structure=supplied, chains=["A"],
                   build_missing_atoms=False, protein_output="again.pdb")
    args = dict(product=second, output=_structure(second))
    answer = _origin(ws_ctx, "A:GLH35.OE2", **args)
    assert answer["origins"][0]["serial"] == 276
    assert [hop["event"] for hop in answer["evidence"]] == [
        second.provenance_id, first.provenance_id]
    _mapping(ws_ctx, first, source).unlink()
    assert _origin(ws_ctx, "A:GLH35.OE2", **args)["status"] == "unknown"


def test_unmapped_writer(ws_ctx, origin_selections):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    copy = ws.root / "copy.pdb"
    copy.write_bytes(ws.resolve(_structure(origin_selections[1])).read_bytes())
    writer = ProvenanceEvent(tool="convert", outputs=[
        ArtifactRef.from_path(copy, "structure", ws.root)])
    ws.ledger.append(writer)
    selected = _call(ws_ctx, "structure_select", structure=copy.name, chains=["A"],
                     build_missing_atoms=False)
    answer = _origin(ws_ctx, "A:GLH35.OE2", product=selected, output=_structure(selected))
    assert answer["status"] == "unknown"
    assert answer["evidence"][-1]["event"] == writer.event_id


def _swapped():
    lines = stages._gro("OE2").splitlines()
    a, b = lines[3:5]
    lines[3:5] = [a[:20] + b[20:], b[:20] + a[20:]]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("change", ["positions", "residue", "names", "element"])
def test_converter_order(ws_ctx, origin_selections, monkeypatch, change):
    gro = stages._gro("OE2")
    selected = origin_selections[0]
    if change in ("names", "element"):
        source = ws_ctx.workspace.root / "different.pdb"
        pdb = (stages.ATOM_ORIGIN / "deposit.pdb").read_text().replace("GLU", "GLH")
        source.write_text(pdb.replace("OE2", "OX2") if change == "names" else
                          pdb.replace("           O\n", "           C\n", 1))
        selected = _call(ws_ctx, "structure_select", structure=source.name, chains=["A"],
                         keep=["HOH"], build_missing_atoms=False)
    changed = {"positions": _swapped(), "residue": gro.replace("GLH", "ALA"),
               "names": gro, "element": gro}[change]
    monkeypatch.setattr(stages, "_gro", lambda oxygen: changed)
    built = stages._origin_build(ws_ctx, selected, "OE2")
    answer = _origin(ws_ctx, stages.OXYGENS[0], product=built, output=built.structure)
    assert answer["status"] == "unknown", answer["origins"]


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("change", ["positions", "names", "residue"])
def test_box_order(ws_ctx, origin_selections, combined, change):
    built = stages._origin_build(ws_ctx, origin_selections[0], "OE2")
    gro = stages._gro("OE2")
    changed = {"positions": _swapped(), "names": gro.replace("OE2", "OE1"),
               "residue": gro.replace("35GLH", "37GLH")}[change]
    ws_ctx.process.answer("gromacs", "editconf", writes={"-o": changed})
    box = dict(structure=built.structure, box_type="cubic", distance_nm=1.2)
    if combined:
        made = _call(ws_ctx, "system_build", **box, topology=built.topology,
                     water="tip3p", solvate=False, neutralize=False)
        output = made.structure
    else:
        made = _call(ws_ctx, "gmx_editconf", **box)
        output = _structure(made)
    answer = _origin(ws_ctx, stages.OXYGENS[0], product=made, output=output)
    assert answer["status"] == "unknown", answer["origins"]
    event = ws_ctx.workspace.ledger.get(made.provenance_id)
    assert all(row["relation"] == "new" for row in event.layouts if row["output"] == output)


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("insert", [True, False], ids=["insert", "wrong_residue"])
def test_solvent_boundary(ws_ctx, origin_selections, combined, insert):
    built = stages._origin_build(ws_ctx, origin_selections[0], "OE2")
    lines = stages._gro("OE2").splitlines()
    water = lines[6:9]
    new = [row[:20] + f"{float(row[20:28]) + 1:8.3f}" + row[28:] for row in water]
    old = [f"   37{row[5:15]}{i:5d}" + row[20:] for i, row in enumerate(water, 8)]
    if not insert:
        new, old = water, [row.replace("SOL", "LIG") for row in old]
    wet = "\n".join([lines[0], "10", *lines[2:6], *new, *old, lines[-1], ""])
    top = (stages.ATOM_ORIGIN / "glh.top").read_text().replace("SOL 1\n", "SOL 2\n")
    ws_ctx.process.answer("gromacs", "solvate", writes={"-o": wet, "-p": top})
    inputs = dict(structure=built.structure, topology=built.topology)
    if combined:
        ws_ctx.process.answer("gromacs", "grompp", writes={"-o": "compiled\n", "-pp": top})
        made = _call(ws_ctx, "system_build", **inputs, water="tip3p", neutralize=False)
        output = made.structure
    else:
        made = _call(ws_ctx, "gmx_solvate", **inputs)
        output = _structure(made)
    answers = [_origin(ws_ctx, f"SOL#{i} OW", product=made, output=output) for i in (1, 2)]
    assert answers[1]["status"] == "unknown"
    if insert:
        assert answers[0]["status"] == "unknown"


@pytest.mark.parametrize("which", [0, 1], ids=["protocol", "alternate"])
def test_run_index_refresh(ws_ctx, origin_selections, which):
    from myrmidon.engines.facts import system_manifest

    builds = [stages._origin_build(ws_ctx, selection, name)
              for selection, name in zip(origin_selections, ("OE2", "OE1"), strict=True)]
    stages._approve_origin_runs(ws_ctx, builds)
    built = builds[which]
    prepared, job, _ = stages._origin_run(ws_ctx, built)
    run = f"md@{job.provenance_id}"
    before = _origin(ws_ctx, stages.OXYGENS[0], run=run)
    assert before["status"] == "exact"
    ws = ws_ctx.workspace
    index = ws.root / "group.ndx"
    index.write_text("[ oxygen ]\n2 3\n")
    refreshed = system_manifest(ws_ctx, dict(structure=ws.resolve(built.structure),
                                topology=ws.resolve(built.topology), index=index))
    assert refreshed.digest != ws.ledger.get(prepared.provenance_id).result.atom_manifest
    assert _origin(ws_ctx, stages.OXYGENS[0], run=run) == before


def test_supplied_run(ws_ctx):
    from tests.conftest import compiles
    from tests.workflow.test_later_session import _fresh_context

    from myrmidon.core.artifacts import sha256_file

    ws = ws_ctx.workspace
    source = ws.root / "system.gro"
    source.write_text(stages._gro("OE2"))
    top = ws.root / "system.top"
    top.write_bytes((stages.ATOM_ORIGIN / "glh.top").read_bytes())
    compiles(ws_ctx.process, top)
    ws_ctx.process.answer("gromacs", "make_ndx", writes={"-o": "[ System ]\n1 2 3 4 5 6 7\n"})
    made = _call(ws_ctx, "system_build", structure=source.name, topology=top.name,
                 solvate=False, neutralize=False)
    stages._approve_origin_runs(ws_ctx, [made])
    prepared, job, _ = stages._origin_run(ws_ctx, made)
    again = _fresh_context(ws_ctx)
    _call(again, "study_open", path=str(ws.root))
    run = f"md@{job.provenance_id}"
    for atom, row in ((stages.OXYGENS[0], 3), (stages.WATER, 5)):
        stages._exact(again, _origin(again, atom, run=run),
                      dict(supplied=True, sha256=sha256_file(source), row=row),
                      made.provenance_id, prepared.provenance_id, job.provenance_id)
    for name in ("protein B:35 OE2", "SOL#2 OW"):
        answer = _origin(again, name, run=run)
        assert answer["status"] == "unknown" and answer["reason"]
    top.write_text(top.read_text() + "\n")
    stages._unknown(_origin(again, stages.WATER, run=run), "system_build")


def test_supplied_box_order(ws_ctx):
    from myrmidon.core.artifacts import sha256_file

    made, _, output = stages._water_replay(ws_ctx, combined=False, ionize=True)
    source = next(ws_ctx.workspace.root.rglob("acetone_alone.gro"))
    stages._exact(ws_ctx, _origin(ws_ctx, "ACT#1 C1", product=made, output=output),
                  dict(supplied=True, sha256=sha256_file(source), row=1), made.provenance_id)
    topology = source.with_suffix(".top")
    topology.write_text(topology.read_text() + "\n")
    answer = _origin(ws_ctx, "ACT#1 C1", product=made, output=output)
    assert answer["status"] == "unknown"


def test_charge_collection_without_bonded_input(ws_ctx, monkeypatch):
    """Lost conversion evidence leaves the charge products usable but untraceable."""
    from tests.workflow import test_atom_witness as witness

    from myrmidon.engines.gromacs import ligand

    _, _, selected = witness._select_copy(ws_ctx, monkeypatch)
    collect = ligand.charged

    def missing_input(ctx, run, facts, *args):
        made = collect(ctx, run, facts, *args)
        (run / (facts["molecule"] + "_h.mol2")).unlink()
        return made

    monkeypatch.setattr(ligand, "charged", missing_input)
    made = witness._parameterize(ws_ctx, selected, booked=True)
    assert made.ok
    answer = _origin(ws_ctx, "LIG#1 C1", product=made, output=_structure(made))
    assert answer["status"] == "unknown"


def test_uncompiled_conversion_keeps_its_own_layout(ws_ctx):
    """The converter can supply a component even when the box prevents compilation."""
    from tests.workflow.test_atom_witness import _peptide_replay

    from myrmidon.core.manifest import read_manifest

    source = _peptide_replay(ws_ctx, True)
    ws_ctx.process.answer("gromacs", "make_ndx", writes={"-o": "[ System ]\n1\n"})
    ws_ctx.process.answer("gromacs", "grompp", returncode=1)
    made = _call(ws_ctx, "system_build", structure=source.name, forcefield="amber99sb-ildn",
                 water="tip3p", ignore_hydrogens=True, solvate=False, neutralize=False)
    top = ws_ctx.workspace.resolve(made.topology)
    manifest = read_manifest(top.with_suffix(".top.system.json"))
    assert manifest.status == "unresolved"
    answer = _origin(ws_ctx, "protein A:1 N", product=made, output=made.structure)
    assert answer["status"] == "exact" and answer["origins"][0]["row"] == 3


@pytest.mark.parametrize("bonds", [True, False], ids=["symmetric", "no-connectivity"])
def test_pose_graph_correspondence(ws_ctx, origin_selections, monkeypatch, bonds):
    """The row the writer copied can be known even when the correspondence is not."""
    from tests.workflow import test_atom_witness as witness

    protein = stages._origin_build(ws_ctx, origin_selections[0], "OE2")
    _, _, ligand = witness._select_copy(ws_ctx, monkeypatch)
    par = witness._parameterize(ws_ctx, ligand)
    _, _, pose = witness._select_copy(ws_ctx, monkeypatch, "pose.pdb")
    ws = ws_ctx.workspace
    renamed = ws.root / "other.pdb"
    text = ws.resolve(pose).read_text().replace("C1 ", "X1 ").replace("C3 ", "X3 ")
    renamed.write_text(text if bonds else text.split("CONECT")[0] + "END\n")
    made = witness._assembly(ws_ctx, protein, par, renamed.name)
    again = witness._reopen(ws_ctx)
    output = next(a.path for a in made.artifacts if a.path.endswith("_pose.gro"))
    position = witness._aspect(again, made, output, "LIG#1 C1", "position")
    if bonds:
        witness._ambiguous(position, {1, 4})
    else:
        stages._unknown(position, "complex_assemble")
    assert position["evidence"][0]["copied_row"] in (1, 4)
    parameter = witness._aspect(again, made, output, "LIG#1 C1", "parameter")
    assert parameter["origins"][0]["serial"] == 41
    assert (parameter["origin"], parameter["other_origin"]) == ("parameter", "position")


def test_fitted_candidate_origins(ws_ctx, monkeypatch):
    from tests.workflow import test_atom_witness as witness

    from myrmidon.orchestration.spec import _reused

    pose, made, record = witness._assessment(ws_ctx, monkeypatch)
    output = record["placement"]["fitted"]["b"]["path"]
    again = witness._reopen(ws_ctx)
    answer = _origin(again, "LIG#1 C1", product=made, output=output)
    stages._exact(again, answer, {"sha256": witness._sha(pose), "row": 4, "serial": 84},
                  made.provenance_id)
    assert (answer["origin"], answer["other_origin"]) == ("position", "parameter")
    stages._unknown(witness._aspect(again, made, output, "LIG#1 C1", "parameter"),
                    "ligand_placement_assessment")

    event = ws_ctx.workspace.ledger.get(made.provenance_id)
    _mapping(again, made, output).unlink()
    assert _reused(again.workspace, event.tool, event.params) is not None


def test_decoy_lost_map(ws_ctx, monkeypatch):
    """Deleting one transform's evidence does not erase its sibling's source."""
    from tests.workflow import test_atom_witness as witness

    pose, made, record = witness._assessment(ws_ctx, monkeypatch)
    paths = [record["placement"]["fitted"][name]["path"]
             for name, move in record["decoys"]["of"].items() if move["candidate"] == "b"]
    _mapping(ws_ctx, made, paths[0]).unlink()
    again = witness._reopen(ws_ctx)
    stages._unknown(witness._aspect(again, made, paths[0], "LIG#1 C1", "position"),
                    "ligand_placement_assessment")
    answer = witness._aspect(again, made, paths[1], "LIG#1 C1", "position")
    stages._exact(again, answer, {"sha256": witness._sha(pose), "row": 4, "serial": 84},
                  made.provenance_id)
    stages._unknown(witness._aspect(again, made, paths[1], "LIG#1 C1", "parameter"),
                    "ligand_placement_assessment")
