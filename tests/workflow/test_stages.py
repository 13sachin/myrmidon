"""A study's stages through the tools, classical, coupled and supplied as a compiled seed:
prepared, run and collected, each run found again as its stage's, continued from its own
line, and measured over the stage a deliverable names."""

from pathlib import Path

import pytest
from tests.conftest import NVT_STAGE, REGION, coupled_study, prepare_and_run, wait_for

from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import REGISTRY


def _run_stage(ws_ctx, name, **call):
    """A stage's run through the one run tool, waited for and collected."""
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": name, **call})
    assert obs.ok, obs.summary
    collected = REGISTRY.call("job_status", ws_ctx, {"job_id": obs.job_id, "wait_seconds": 20})
    return obs, collected


@pytest.fixture
def shapes(ws_ctx):
    """A study approved for a classical run, a coupled minimisation and run, and a batch
    minimising the classical run's frames."""
    return coupled_study(ws_ctx, [
        {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 100, "sampling_ps": 0.05},
        {"name": "cool", "kind": "molecular_dynamics", "annealing_factor": 0.95,
         "regime": "qmmm", "steps": 10,
         "temperature_k": 300,
         "qm_region": REGION},
        {"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
         "steps": 10,
         "qm_region": REGION},
        {"name": "frames", "kind": "energy_minimization", "starts_from": "md", "steps": 10,
         "scan": {"parameter": "frames", "values": [0]}}])


def _md(ws_ctx):
    """The classical stage prepared and run: its submission and its collection."""
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"}).ok
    md, done = _run_stage(ws_ctx, "md")
    assert done.ok, done.summary
    return md, done


def _system(ws_ctx) -> dict:
    return {"structure": next(f.path for f in read_protocol(ws_ctx.workspace).system.files
                              if f.kind == "structure")}


def test_a_classical_run_is_found_again_as_its_stages_one_run(ws_ctx, shapes):
    from myrmidon.core.lineage import stage_run as collected_run

    _md(ws_ctx)
    assert collected_run(ws_ctx.workspace, "md")[2] == 1
    event = next(e for e in ws_ctx.workspace.ledger.events() if e.tool == "stage_run" and e.ok)
    assert {i.role for i in event.inputs} >= {"inputs.tpr", "inputs.mdp"}
    # a scan over its frames reads the trajectory that run wrote, all in one batch
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "frames"}).ok
    frames, done = _run_stage(ws_ctx, "frames")
    assert frames.command[1:3] == ["-m", "myrmidon.engines.gromacs.batch"]
    assert done.ok, done.summary


def _steps_of(ws_ctx, submitted) -> int:
    """The steps the run input a submission runs states, as its compile or extension wrote."""
    from myrmidon.engines.gromacs.run import run_input_held

    tpr = ws_ctx.workspace.resolve(submitted.command[submitted.command.index("-s") + 1])
    return int(run_input_held(Path(tpr)).value["nsteps"])


def _extended(ws_ctx, n: int) -> int:
    """The steps the stage's ``n``-th extension reaches; convert-tpr writing it."""
    ws_ctx.process.answer("gromacs", "convert-tpr", writes={"-o": f"extended {n}\n"})
    extended = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                                   "extend_ps": 1.0})
    assert extended.ok, extended.summary
    assert wait_for(ws_ctx, extended.job_id).ok
    return _steps_of(ws_ctx, extended)


def test_a_classical_stage_extends_its_own_line_until_it_is_prepared_afresh(ws_ctx,
                                                                           nvt_ran_once):
    """Each extension goes further than the last; a stage prepared and run afresh continues
    its new line, not an older extension."""
    first, second = _extended(ws_ctx, 1), _extended(ws_ctx, 2)
    assert second > first > NVT_STAGE["steps"]
    _, again = prepare_and_run(ws_ctx, "nvt", {"structure": nvt_ran_once["structure"]})
    assert wait_for(ws_ctx, again.job_id).ok
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True})
    assert _steps_of(ws_ctx, goes_on) == NVT_STAGE["steps"]


def test_a_coupled_run_takes_the_restart_of_the_stage_it_starts_from(ws_ctx, shapes):
    _md(ws_ctx)
    system = _system(ws_ctx)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "cool", **system}).ok
    cool, done = _run_stage(ws_ctx, "cool")
    assert done.ok, done.summary
    assert cool.command[0].endswith("cpmd.x")
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "hot", **system}).ok
    _, done = _run_stage(ws_ctx, "hot")
    assert done.ok, done.summary
    held = next(e for e in reversed(list(ws_ctx.workspace.ledger.events()))
                if e.tool == "stage_run" and e.ok)
    assert "inputs.restart" in {i.role for i in held.inputs}


def test_every_deliverable_is_measured_through_one_tool_on_either_regime(ws_ctx):
    """A property of a classical stage and of a coupled one is one call, named by deliverable:
    which extractor reads what is the harness's."""

    observables = {
        "T md": {"property": "temperature", "over": "md"},
        "drift md": {"property": "conserved_energy", "over": "md", "statistics": ["drift"]},
        "T hot": {"property": "temperature", "over": "hot"},
        "drift hot": {"property": "conserved_energy", "over": "hot", "statistics": ["drift"]},
        "dipole prod": {"property": "dipole_moment", "over": "prod"},
    }
    coupled_study(ws_ctx, [
        {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 100, "sampling_ps": 0.05},
        {"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
         "steps": 10,
         "qm_region": REGION},
        {"name": "prod", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
         "steps": 10,
         "temperature_k": 300, "qm_region": REGION}], observables=observables)
    assert [d.tool for d in read_protocol(ws_ctx.workspace).observables.values()] == [""] * 5
    assert read_protocol(ws_ctx.workspace).observables
    # nothing has run: measured as approved or not at all
    early = REGISTRY.call("observable_measure", ws_ctx, {"deliverable": "T md"})
    assert early.ok is False
    system = next(f.path for f in read_protocol(ws_ctx.workspace).system.files
                  if f.kind == "structure")
    for stage in ("md", "hot", "prod"):
        assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage, "structure": system}).ok
        assert _run_stage(ws_ctx, stage)[1].ok
    measured = {name: REGISTRY.call("observable_measure", ws_ctx, {"deliverable": name})
                for name in observables}
    assert all(obs.ok for obs in measured.values()), {
        name: obs.summary[:150] for name, obs in measured.items() if not obs.ok}
    events = [e for e in ws_ctx.workspace.ledger.events()
              if e.tool == "observable_measure" and e.ok]
    assert {e.params["deliverable"] for e in events} == set(measured)
    assert all(e.params["property"] for e in events)
    # a stage and a property, without a mandate's deliverable
    by_stage = REGISTRY.call("observable_measure", ws_ctx,
                             {"stage": "prod", "property": "dipole_moment"})
    assert by_stage.ok, by_stage.summary
    diagnosed = {stage: REGISTRY.call("stage_inspect", ws_ctx, {"stage": stage})
                 for stage in ("md", "hot")}
    assert diagnosed["md"].finished_normally is True, diagnosed["md"].summary
    assert diagnosed["hot"].finished_normally is True, diagnosed["hot"].summary


def test_a_compiled_seed_workflow(supplied_study):
    """Supplied approval → preparation → booking → collected evidence, without grompp."""
    from myrmidon.core.mandate import read_mandate
    from myrmidon.execution.jobs import existing_jobstore

    ctx, ws = supplied_study, supplied_study.workspace
    job = REGISTRY.call("stage_run", ctx, {"stage": "supplied", "cores": 2, "walltime_min": 1})
    assert job.ok, job.summary
    record = existing_jobstore(ws).get(job.job_id)
    assert len(record.spec.receipt_inputs) == 3
    assert record.meta["seed_coverage"]["science"] == "unverified"
    done = REGISTRY.call("job_status", ctx, {"job_id": job.job_id, "wait_seconds": 30})
    assert done.ok, done.summary
    assert {a.role for a in done.artifacts} >= {"qm_log", "qm_trajectory"}
    inspected = REGISTRY.call("stage_inspect", ctx, {"stage": "supplied"})
    assert inspected.ok, inspected.summary
    submission = ws.ledger.get(job.provenance_id)
    assert submission.mandate == read_mandate(ws).digest
    assert len(submission.inputs) == 3
    assert not any(event.tool in {"grompp", "qm_region", "inputset_apply"}
                   for event in ws.ledger.events())


# Atom origins are asked through the delivered ledger view. Deposited origins identify
# (sha256, model, row, label, serial); created origins identify (event, output, ordinal).
# Evidence is ordered from the requested output back towards its source, including the
# operation, event, and SHA-256 at each hop. An unknown ends at the first missing hop.
ATOM_ORIGIN = Path(__file__).parents[1] / "fixtures" / "atom_origin"
OXYGENS = ("protein A:35 OE2", "protein A:35 OE1")
WATER = "SOL#1 OW"


def _call(ctx, tool, **params):
    obs = REGISTRY.call(tool, ctx, params)
    assert obs.ok, obs.model_dump()
    return obs


def _deposit_rows():
    import hashlib

    deposit = (ATOM_ORIGIN / "deposit.pdb").read_bytes()
    atoms = [row for row in deposit.decode().splitlines() if row.startswith(("ATOM", "HETATM"))]
    origins = [dict(sha256=hashlib.sha256(deposit).hexdigest(), model=1, row=i,
                    label=f"{row[21]}:{row[17:20].strip()}{int(row[22:26])}.{row[12:16].strip()}",
                    serial=int(row[6:11])) for i, row in enumerate(atoms, 1)]
    xyz = [tuple(float(row[i:i + 8]) for i in (30, 38, 46)) for row in atoms]
    return origins, xyz


def _origin(ctx, atom, *, product=None, output=None, run=None):
    from myrmidon.core.observation import delivery_view

    target = {"run": run} if run else {"event": product.provenance_id, "output": output}
    answer = _call(ctx, "study_ledger", what="atom_origin", atom=atom, **target)
    data = delivery_view(answer)["data"]
    assert data["status"] in {"exact", "ambiguous", "unknown", "created"}
    assert data["evidence"]
    return data


def _exact(ctx, answer, expected, *events):
    assert answer["status"] == "exact"
    assert len(answer["origins"]) == 1
    assert {k: answer["origins"][0][k] for k in expected} == expected
    trail = {hop["event"] for hop in answer["evidence"]}
    assert set(events) <= trail
    for event_id in events:
        event = ctx.workspace.ledger.get(event_id)
        hashes = {ref.sha256 for ref in (*event.inputs, *event.outputs)}
        hashes.update(row["mapping_sha256"] for row in event.layouts
                      if row.get("mapping_sha256"))
        assert any(hop["event"] == event_id and hop["sha256"] in hashes
                   for hop in answer["evidence"])
    return answer["origins"][0]


def _unknown(answer, operation):
    assert answer["status"] == "unknown"
    assert not answer.get("origins")
    assert answer["evidence"][-1]["operation"] == operation


@pytest.fixture
def origin_selections(ws_ctx, monkeypatch):
    import httpx

    def offline(*args, **kwargs):
        raise AssertionError("the replay uses local structures only")

    monkeypatch.setattr(httpx, "get", offline)
    ws = ws_ctx.workspace
    source = ws.root / "deposit.pdb"
    source.write_bytes((ATOM_ORIGIN / "deposit.pdb").read_bytes())
    selected = [_call(ws_ctx, "structure_select", structure=source.name, chains=["A"],
                      keep=["A:HOH187"], mutations=["A:GLU35->GLH"],
                      proton_on=[f"A:GLU35:{oxygen}"], build_missing_atoms=False,
                      protein_output=f"{oxygen}.pdb") for oxygen in ("OE2", "OE1")]
    return selected


def _structure(obs):
    return next(a.path for a in obs.artifacts if a.role == "structure")


def _gro(oxygen):
    """Simulate the converter with its force-field order, using only deposited geometry."""
    _, xyz = _deposit_rows()
    cd, oe1, oe2, ow = [tuple(v / 10 for v in point) for point in xyz]
    if oxygen == "OE1":
        oe1, oe2 = oe2, oe1
    he2 = (oe2[0], oe2[1], oe2[2] - .10)
    waters = [(ow[0] + dx, ow[1] + .059, ow[2]) for dx in (.076, -.076)]
    names = ("CD", "OE1", "OE2", "HE2", "OW", "HW1", "HW2")
    rows = [f"{35 if i <= 4 else 36:5d}{'GLH' if i <= 4 else 'SOL':<5}{name:>5}{i:5d}"
            + "".join(f"{v:8.3f}" for v in point)
            for i, (name, point) in enumerate(
                zip(names, (cd, oe1, oe2, he2, ow, *waters), strict=True), 1)]
    return "\n".join(["carboxylate and water", "7", *rows, "   3.00000   3.00000   3.00000", ""])


def _origin_build(ctx, selected, oxygen, *, opaque=False):
    from tests.conftest import compiles

    # The converter reports input heavy rows in output order. For the opaque
    # converter, each pair of prot_sort_* groups describes an unordered relation.
    reorder = "[ prot_sort ]\n" + ("1 2 3 4\n" if oxygen == "OE2" else "1 3 2 4\n")
    if opaque:
        reorder = ("[ prot_sort_source_1 ]\n1\n[ prot_sort_target_1 ]\n1\n"
                   "[ prot_sort_source_2 ]\n2 3\n[ prot_sort_target_2 ]\n2 3\n"
                   "[ prot_sort_source_3 ]\n4\n[ prot_sort_target_3 ]\n4\n")
    top = ATOM_ORIGIN / "glh.top"
    ctx.process.answer("gromacs", "pdb2gmx", writes={
        "-o": _gro(oxygen),
        "-p": '#include "amber99sb-ildn.ff/forcefield.itp"\n' + top.read_text(),
        "amber99sb-ildn.ff/forcefield.itp": "[ defaults ]\n1 2 yes 0.5 0.8333\n",
        "-n": reorder})
    ctx.process.answer("gromacs", "make_ndx", writes={"-o": "[ System ]\n1 2 3 4 5 6 7\n"})
    compiles(ctx.process, top)
    return _call(ctx, "system_build", structure=_structure(selected), forcefield="amber99sb-ildn",
                 water="tip3p", solvate=False, neutralize=False)


def _approve_origin_runs(ctx, builds, ceiling=5000.0):
    from myrmidon.core import mandate as mandates

    first, *others = builds
    _call(ctx, "protocol_write", system_files=[{"path": first.structure, "kind": "structure"},
          {"path": first.topology, "kind": "topology"}], hamiltonian={"mm": "amber"},
          stages=[dict(NVT_STAGE, name="md", steps=10)])
    _call(ctx, "mandate_write", question="Run both preparations", ceiling_core_h=ceiling,
          system_files=[p for b in others for p in (b.structure, b.topology)])
    mandates.record_approval(ctx.workspace, mandates.read_mandate(ctx.workspace),
                             approver="researcher", via="terminal")


def _origin_run(ctx, built):
    prepared = _call(ctx, "stage_prepare", stage="md", structure=built.structure,
                     topology=built.topology)
    job, done = _run_stage(ctx, "md", cores=2, walltime_min=1)
    assert done.ok, done.summary
    return prepared, job, done


def _selection_check(ctx, selected):
    origins, _ = _deposit_rows()
    output = _structure(selected[1])
    lines = [row for row in ctx.workspace.resolve(output).read_text().splitlines()
             if row.startswith(("ATOM", "HETATM"))]
    assert [row[12:16].strip() for row in lines] == ["CD", "OE2", "OE1", "O"]
    assert lines[-1][21] != "A" and int(lines[-1][22:26]) == 1
    _exact(ctx, _origin(ctx, "A:GLH35.OE2", product=selected[1], output=output), origins[1],
           selected[1].provenance_id)
    _mapping(ctx, selected[1], output)


def _build_check(ctx, selected):
    origins, _ = _deposit_rows()
    for selection, proton, rows in zip(selected, ("OE2", "OE1"), ((3, 2), (2, 3)), strict=True):
        built = _origin_build(ctx, selection, proton)
        for name, row in zip(OXYGENS, rows, strict=True):
            _exact(ctx, _origin(ctx, name, product=built, output=built.structure), origins[row - 1],
                   selection.provenance_id, built.provenance_id)
        bonds = ctx.workspace.resolve(built.topology).read_text().split("[ bonds ]")[1]
        assert (3, 4) in [tuple(map(int, line.split()[:2])) for line in
                          bonds.split("[")[0].splitlines() if line.strip()]
        added = _origin(ctx, "protein A:35 HE2", product=built, output=built.structure)
        assert added["status"] == "created"
        origin, = added["origins"]
        assert origin["event"] == built.provenance_id and origin["ordinal"] == 4
        assert origin["output"] in {built.structure, _recorded_output(ctx, built, "processed.gro")}
        assert "serial" not in origin and "model" not in origin
        mapping = _mapping(ctx, built, built.structure)
        manifest = ctx.workspace.resolve(built.topology).with_suffix(".top.system.json").read_text()
        import hashlib

        assert ctx.workspace.relpath(mapping) in manifest
        assert hashlib.sha256(mapping.read_bytes()).hexdigest() in manifest


def _run_check(ctx, selected):
    import math

    from tests.workflow.test_later_session import _fresh_context

    origins, xyz = _deposit_rows()
    builds = [_origin_build(ctx, sel, proton)
              for sel, proton in zip(selected, ("OE2", "OE1"), strict=True)]
    _approve_origin_runs(ctx, builds)
    runs = [_origin_run(ctx, built) for built in builds]
    copied = _origin_build(ctx, selected[0], "OE2")
    ws = ctx.workspace
    assert copied.provenance_id != builds[0].provenance_id
    assert ws.resolve(copied.structure).read_bytes() == ws.resolve(builds[0].structure).read_bytes()
    reopened = _fresh_context(ctx)
    _call(reopened, "study_open", path=str(ws.root))
    before = _origin_read_state(reopened)
    distances, deposited = [], []
    for i in (0, 1, 0):
        built, selection = builds[i], selected[i]
        prepared, job, done = runs[i]
        run = f"md@{job.provenance_id}"
        rows = (3, 2, 4) if i == 0 else (2, 3, 4)
        # Read the unchanged initial frame in GRO order; the query supplies the
        # deposited serial to use when following the same physical oxygen.
        lines = ws.resolve(built.structure).read_text().splitlines()[2:-1]
        coords = [tuple(float(line[k:k + 8]) * 10 for k in (20, 28, 36)) for line in lines]
        import MDAnalysis as mda
        import numpy as np

        trajectory = next(a.path for a in done.artifacts if a.role == "trajectory")
        frame = mda.Universe(str(ws.resolve(built.structure)), str(ws.resolve(trajectory)))
        assert np.allclose(frame.trajectory[0].positions, coords, atol=.011, rtol=0)
        answers = [_origin(reopened, name, run=run) for name in (*OXYGENS, WATER)]
        assert all(hop["event"] != copied.provenance_id
                   for answer in answers for hop in answer["evidence"])
        resolved = [_exact(reopened, answer, origins[row - 1], selection.provenance_id,
                           built.provenance_id, prepared.provenance_id, job.provenance_id)["serial"]
                    for answer, row in zip(answers, rows, strict=True)]
        by_serial = dict(zip(resolved, (coords[2], coords[1], coords[4]), strict=True))
        distances.append(math.dist(coords[2], coords[4]))
        deposited.append(math.dist(by_serial[277], by_serial[1060]))
        assert round(distances[-1], 3) == round(math.dist(xyz[rows[0] - 1], xyz[3]), 3)
        assert round(deposited[-1], 3) == round(math.dist(xyz[2], xyz[3]), 3)
    assert [round(v, 3) for v in distances] == [2.812, 3.172, 2.812]
    assert round(distances[1] - distances[0], 3) == .360
    assert round(deposited[1] - deposited[0], 3) == .000
    assert _origin_read_state(reopened) == before




def _mapping(ctx, product, output):
    """Use the producer's layout reference, never discover a map by its file name."""
    import hashlib

    event = ctx.workspace.ledger.get(product.provenance_id)
    layout = next((row for row in event.layouts if row["output"] == output), {})
    assert layout.get("mapping"), layout
    path = ctx.workspace.root / layout["mapping"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == layout["mapping_sha256"]
    return path


@pytest.mark.parametrize("control", ["missing", "altered", "opaque"])
def test_atom_origin_build_limits(ws_ctx, origin_selections, control):
    selection = origin_selections[0]
    built = _origin_build(ws_ctx, selection, "OE2", opaque=control == "opaque")
    if control != "opaque":
        mapping = _mapping(ws_ctx, built, built.structure)
        if control == "missing":
            mapping.unlink()
        else:
            mapping.write_bytes(mapping.read_bytes() + b"\n")
    origins, _ = _deposit_rows()
    for atom in OXYGENS:
        result = _origin(ws_ctx, atom, product=built, output=built.structure)
        if control == "opaque":
            assert result["status"] == "ambiguous"
            assert len(result["origins"]) == 2
            assert {o["serial"] for o in result["origins"]} == {276, 277}
            assert {o["row"] for o in result["origins"]} == {2, 3}
            assert not result.get("preferred")
        else:
            _unknown(result, "system_build")
    if control == "opaque":
        _exact(ws_ctx, _origin(ws_ctx, WATER, product=built, output=built.structure), origins[3],
               selection.provenance_id, built.provenance_id)


@pytest.mark.parametrize("control", ["missing", "altered", "opaque", "receipt"])
def test_atom_origin_run_limits(ws_ctx, origin_selections, control):
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon.execution.receipt import BEFORE

    selection = origin_selections[0]
    built = _origin_build(ws_ctx, selection, "OE2", opaque=control == "opaque")
    if control in ("missing", "altered"):
        mapping = _mapping(ws_ctx, built, built.structure)
        if control == "missing":
            mapping.unlink()
        else:
            mapping.write_bytes(mapping.read_bytes() + b"\n")
    _approve_origin_runs(ws_ctx, [built])
    _, job, _ = _origin_run(ws_ctx, built)  # Missing ancestry never blocks preparation or booking.
    assert job.core_h_estimate == .034
    if control == "receipt":
        spec = existing_jobstore(ws_ctx.workspace).get(job.job_id).spec
        receipt = Path(spec.receipt) / BEFORE
        lines = receipt.read_text().splitlines()
        receipt.write_text("\n".join("0" * 64 + row[64:] for row in lines) + "\n")
    run = f"md@{job.provenance_id}"
    for atom in OXYGENS:
        result = _origin(ws_ctx, atom, run=run)
        if control == "opaque":
            assert result["status"] == "ambiguous"
            assert sorted(o["serial"] for o in result["origins"]) == [276, 277]
            assert not result.get("preferred")
        else:
            _unknown(result, "stage_run" if control == "receipt" else "system_build")
    if control == "opaque":
        _exact(ws_ctx, _origin(ws_ctx, WATER, run=run), _deposit_rows()[0][3],
               selection.provenance_id, built.provenance_id, job.provenance_id)


@pytest.fixture
def legacy_origin_records(ws_ctx):
    import shutil

    ws = ws_ctx.workspace
    paths = [ws.ledger.path, ws.root / "legacy_manifest.json", ws.root / "legacy_mapping.json"]
    names = ("legacy_ledger.jsonl", "legacy_manifest.json", "legacy_mapping.json")
    for path, name in zip(paths, names, strict=True):
        shutil.copyfile(ATOM_ORIGIN / name, path)
    return {path: path.read_bytes() for path in paths}


def test_legacy_atom_records_load_without_rewriting(ws_ctx, legacy_origin_records):
    import hashlib
    import json

    from myrmidon.core.contracts import AtomMapping
    from myrmidon.core.manifest import read_manifest
    from myrmidon.core.stage_run import StageRun

    ws = ws_ctx.workspace
    assert StageRun.resolve(ws, run="md@ev-old-run").root_submission == "ev-old-run"
    manifest_path = ws.root / "legacy_manifest.json"
    payload = json.loads(legacy_origin_records[manifest_path])
    digest = payload.pop("digest")
    assert hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
                          ).hexdigest() == digest
    manifest = read_manifest(manifest_path)
    assert manifest is not None and manifest.digest == digest
    mapping = AtomMapping.read(ws.root / "legacy_mapping.json",
                               manifest.solvent_replacement.mapping.sha256)
    assert mapping.targets[0].source_ordinals == [1, None]
    assert {path: path.read_bytes() for path in legacy_origin_records} == legacy_origin_records


def test_legacy_atom_lookup_keeps_records_unchanged(ws_ctx, legacy_origin_records):
    _unknown(_origin(ws_ctx, OXYGENS[0], run="md@ev-old-run"), "stage_run")
    assert {path: path.read_bytes() for path in legacy_origin_records} == legacy_origin_records


@pytest.mark.parametrize("dependency", ["map", "source_alias", "outside"])
def test_atom_origin_dependencies_obey_access(ws_ctx, origin_selections, tmp_path, monkeypatch,
                                             dependency):
    from myrmidon.core.observation import delivery_view

    ws = ws_ctx.workspace
    selection = origin_selections[1]
    output = _structure(selection)
    source = ws.root / "deposit.pdb"
    if dependency == "map":
        protected = _mapping(ws_ctx, selection, output)
        ws.restrict_access((ws.relpath(protected),), blinded=False)
    else:
        protected = (ws.root / "held.pdb" if dependency == "source_alias"
                     else tmp_path / "outside.pdb")
        source.rename(protected)
        source.symlink_to(protected)
        if dependency == "source_alias":
            ws.restrict_access((ws.relpath(protected),), blinded=False)
    import builtins
    import io

    def guarded_open(original):
        def read(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                assert Path(path).resolve() != protected.resolve(), "protected evidence was read"
            return original(path, *args, **kwargs)
        return read

    monkeypatch.setattr(io, "open", guarded_open(io.open))
    monkeypatch.setattr(builtins, "open", guarded_open(builtins.open))
    result = REGISTRY.call("study_ledger", ws_ctx, {"what": "atom_origin", "atom": "A:GLH35.OE2",
                           "event": selection.provenance_id, "output": output})
    assert not result.ok
    assert result.error and result.error.code in {"FILE_SEALED", "FILE_OUTSIDE_STUDY",
                                                 "ACCESS_OUTSIDE_SESSION"}
    data = delivery_view(result).get("data", {})
    assert not data.get("origins")
    assert not data.get("evidence")


def _expanded_mapping(ctx, product, output):
    """Expand a recorded copy range independently of the reader under test.

    Each range has first source and target ordinals, count, strides and template
    offsets (zero-based). A null source denotes creation at the target ordinal.
    Exceptions are explicit target/source ordinal pairs.
    """
    import json

    path = _mapping(ctx, product, output)
    payload = json.loads(path.read_text())
    target = next(row for row in payload["targets"] if row["target"]["path"] == output)
    rows = {}
    assert "ranges" in target, "atom copy ranges are absent"
    for block in target["ranges"]:
        for copy in range(block["count"]):
            for offset in block["offsets"]:
                ordinal = block["target_start"] + copy * block["target_stride"] + offset
                assert ordinal not in rows
                source = block["source_start"]
                rows[ordinal] = (None if source is None else
                                 source + copy * block["source_stride"] + offset)
    for target_row, source_row in target.get("exceptions", []):
        assert target_row not in rows
        rows[target_row] = source_row
    return rows, target["ranges"]


def _recorded_output(ctx, product, name):
    event = ctx.workspace.ledger.get(product.provenance_id)
    return next(a.path for a in event.outputs if Path(a.path).name == name)


def _water_count():
    from tests.conftest import GROMACS_FIXTURES

    text = (GROMACS_FIXTURES / "build_solvate.top").read_text().split("[ molecules ]")[-1]
    return next(int(row.split()[1]) for row in text.splitlines() if row.startswith("SOL "))


def _replacement_copies():
    import re

    from tests.conftest import GROMACS_FIXTURES

    text = (GROMACS_FIXTURES / "build_genion.err").read_text()
    return {ion: int(copy) + 1 for copy, ion in re.findall(
        r"Replacing solvent molecule (\d+) \(atom \d+\) with (\w+)", text)}


def _water_replay(ctx, *, combined, ionize=False, scale=1):
    import shutil

    from tests.conftest import ACETONE
    from tests.conftest import GROMACS_FIXTURES as fixtures

    ws = ctx.workspace
    folder = ws.stage("input")
    for name in ("acetone_alone.gro", "acetone_alone.top", "acetone.itp"):
        shutil.copyfile(ACETONE / name, folder / name)
    shutil.copytree(ACETONE / "amber03.ff", folder / "amber03.ff")
    source = ws.relpath(folder / "acetone_alone.gro")
    topology = ws.relpath(folder / "acetone_alone.top")
    count = _water_count() * scale
    solvate = (fixtures / "build_solvate.gro").read_text().splitlines()
    solute, waters = solvate[2:12], solvate[12:-1] * scale

    def gro(rows):
        atoms = []
        for i, row in enumerate(rows, 1):
            resid = int(row[:5]) if i <= 10 else (i - 11) // 3 + 2
            if row[5:10].strip() in ("NA", "CL"):
                resid = count - 2 + (2 if row[5:10].strip() == "NA" else 3)
            atoms.append(f"{resid:5d}" + row[5:15] + f"{i:5d}" + row[20:])
        return "\n".join([solvate[0], str(len(rows)), *atoms, solvate[-1], ""])

    def engine_log(name):
        import re

        text = (fixtures / name).read_text()
        counts = {329: count, 330: count + 1, 987: 3 * count, 997: 10 + 3 * count}
        return re.sub(r"\b(329|330|987|997)\b", lambda m: str(counts[int(m[0])]), text)

    top = (fixtures / "build_solvate.top").read_text().replace("329", str(count))
    expanded = (fixtures / "build_grompp_pp.top").read_text().replace("329", str(count))
    ions = (fixtures / "build_genion.gro").read_text().splitlines()[-3:-1]
    removed = set(_replacement_copies().values())
    surviving = [row for i in range(count) if i + 1 not in removed
                 for row in waters[i * 3:i * 3 + 3]]
    ion_top = (fixtures / "build_genion.top").read_text().replace("327", str(count - 2))
    ion_types = ("\n[ moleculetype ]\nNA 1\n[ atoms ]\n1 NA 1 NA NA 1 1 23\n"
                 "[ moleculetype ]\nCL 1\n[ atoms ]\n1 CL 1 CL CL 1 -1 35.45\n")
    # The captured top depends on installed ion types. Supply their explicit
    # definitions in the simulated topology so the manifest can read it offline.
    ion_top = ion_top.replace("[ system ]", ion_types + "\n[ system ]")
    ion_expanded = expanded.replace("[ system ]", ion_types + "\n[ system ]").replace(
        f"SOL               {count}", f"SOL {count - 2}\nNA 1\nCL 1")
    ctx.process.answer("gromacs", "editconf", writes={"-o": fixtures / "build_editconf.gro"})
    ctx.process.answer("gromacs", "solvate", stderr=engine_log("build_solvate.err"),
                       writes={"-o": (fixtures / "build_solvate.gro" if scale == 1
                                      else gro(solute + waters)),
                               "-p": top})
    ctx.process.answer("gromacs", "grompp", writes={"-o": "compiled\n", "-pp": expanded})
    ctx.process.answer("gromacs", "genion", stderr=engine_log("build_genion.err"),
                       stdout=(fixtures / "build_genion.out").read_text(),
                       writes={"-o": (fixtures / "build_genion.gro" if scale == 1
                                       else gro(solute + surviving + ions)), "-p": ion_top})
    ctx.process.answer("gromacs", "make_ndx", writes={"-o": "[ System ]\n1\n"})
    if combined:
        # grompp used for the manifest of the ionized system sees its actual topology.
        ctx.process.answer("gromacs", "grompp", writes={"-o": "compiled\n",
                          "-pp": ion_expanded if ionize else expanded})
        built = _call(ctx, "system_build", structure=source, topology=topology, water="spc",
                      box_type="cubic", distance_nm=1.2, neutralize=False,
                      concentration_mol_l=.15 if ionize else 0,
                      positive_ion="NA", negative_ion="CL")
        return built, _recorded_output(ctx, built, "solvated.gro"), built.structure
    boxed = _call(ctx, "gmx_editconf", structure=source, box_type="cubic", distance_nm=1.2)
    wet = _call(ctx, "gmx_solvate", structure=_structure(boxed), topology=topology)
    if not ionize:
        return wet, _structure(wet), _structure(wet)
    wet_top = next(a.path for a in wet.artifacts if a.role == "topology")
    ions = _call(ctx, "gmx_genion", structure=_structure(wet), topology=wet_top,
                 concentration_mol_l=.15, neutralize=False)
    return ions, _structure(wet), _structure(ions)


def _solvation_check(ws_ctx, _selected, combined):
    product, wet, _ = _water_replay(ws_ctx, combined=combined)
    count = _water_count()
    assert count == 329
    rows, blocks = _expanded_mapping(ws_ctx, product, wet)
    # All ten solute ordinals survive the measured translation. Each new water
    # atom has its own output ordinal, including each of the two hydrogens.
    assert rows == {**dict(zip(range(1, 11), range(1, 11), strict=True)),
                    **dict.fromkeys(range(11, 11 + 3 * count))}
    created, = [b for b in blocks if b["source_start"] is None]
    assert created["count"] == count and created["offsets"] == [0, 1, 2]
    assert len({row for row, source in rows.items() if source is None}) == 987
    # Check both ends of the compact population through the named query as well.
    for copy in (1, count):
        for offset, name in enumerate(("OW", "HW1", "HW2"), 1):
            answer = _origin(ws_ctx, f"SOL#{copy} {name}", product=product, output=wet)
            assert answer["status"] == "created"
            origin, = answer["origins"]
            assert (origin["event"], origin["output"], origin["ordinal"]) == (
                product.provenance_id, wet, 10 + 3 * (copy - 1) + offset)
    if combined:
        assert _storage_bytes(ws_ctx, product) <= 16 * 1024


def _replacement_check(ws_ctx, _selected, combined):
    product, wet, output = _water_replay(ws_ctx, combined=combined, ionize=True)
    count = _water_count()
    removed = _replacement_copies()
    assert removed == {"CL": 66, "NA": 223}
    survivors = [10 + 3 * (copy - 1) + offset for copy in range(1, count + 1)
                 if copy not in removed.values() for offset in (1, 2, 3)]
    assert len(survivors) == 981
    rows, _ = _expanded_mapping(ws_ctx, product, output)
    source_rows = [*range(1, 11), *survivors, None, None]
    assert rows == dict(enumerate(source_rows, 1))
    assert len(set(survivors)) == len(survivors)
    for ion, ordinal in (("NA", 11 + len(survivors)), ("CL", 12 + len(survivors))):
        answer = _origin(ws_ctx, f"{ion}#1 {ion}", product=product, output=output)
        assert answer["status"] == "created"
        origin, = answer["origins"]
        assert (origin["event"], origin["ordinal"]) == (product.provenance_id, ordinal)
        assert origin["output"] != wet
    for copy in (1, 66, 222, count - 2):
        for offset, name in enumerate(("OW", "HW1", "HW2")):
            answer = _origin(ws_ctx, f"SOL#{copy} {name}", product=product, output=output)
            assert answer["status"] == "created"
            origin, = answer["origins"]
            assert (origin["output"], origin["ordinal"]) == (
                wet, survivors[3 * (copy - 1) + offset])


def _origin_read_state(ctx):
    from myrmidon.core import mandate as mandates
    from myrmidon.execution.jobs import existing_jobstore, spent_under_mandates

    ws = ctx.workspace
    records = [ws.ledger.path, *ws.root.rglob("*.system.json")]
    for event in ws.ledger.events():
        records += [ws.root / row["mapping"] for row in event.layouts if row.get("mapping")]
    store = existing_jobstore(ws)
    return (mandates.read_mandate(ws).digest, {p: p.read_bytes() for p in records},
            [row.model_dump(mode="json") for row in store.list()],
            spent_under_mandates(ws, mandates.approved_digests(ws),
                                 ctx.backend, ctx.config.compute))


def test_atom_origin_rejects_mismatched_map_endpoint(ws_ctx, origin_selections):
    import hashlib
    import json

    first, second = origin_selections
    ws = ws_ctx.workspace
    original = _mapping(ws_ctx, first, _structure(first))
    other = _mapping(ws_ctx, second, _structure(second))
    other.write_bytes(original.read_bytes())
    digest = hashlib.sha256(other.read_bytes()).hexdigest()
    # A deliberately inconsistent legacy-style record in this isolated study:
    # even a correctly hashed map does not belong to another producer/output.
    ledger = [json.loads(line) for line in ws.ledger.path.read_text().splitlines()]
    for event in ledger:
        if event["event_id"] != second.provenance_id:
            continue
        for row in event["layouts"]:
            if row.get("mapping") == ws.relpath(other):
                row["mapping_sha256"] = digest
        for ref in event["inputs"] + event["outputs"]:
            if ref["path"] == ws.relpath(other):
                ref.update(sha256=digest, size_bytes=other.stat().st_size)
    ws.ledger.path.write_text("".join(json.dumps(event) + "\n" for event in ledger))
    _unknown(_origin(ws_ctx, "A:GLH35.OE2", product=second, output=_structure(second)),
             "structure_select")


def _storage_bytes(ctx, product):
    import json

    ws = ctx.workspace
    event = next(json.loads(line) for line in ws.ledger.path.read_text().splitlines()
                 if json.loads(line)["event_id"] == product.provenance_id)
    refs = {row["mapping"]: row["mapping_sha256"] for row in event["layouts"]
            if row.get("mapping")}
    assert refs
    payload = sum((ws.root / name).stat().st_size for name in refs)
    # Counterfactual serialization of precisely this replay without the optional
    # correspondence references. All unrelated ledger and manifest bytes cancel.
    def without_maps(value):
        if isinstance(value, dict):
            return {k: without_maps(v) for k, v in value.items()
                    if k not in ("mapping", "mapping_sha256", "atom_mappings")}
        if isinstance(value, list):
            return [without_maps(row) for row in value
                    if not (isinstance(row, dict) and row.get("path") in refs)]
        return value

    def delta(record):
        return len(json.dumps(record).encode()) - len(json.dumps(without_maps(record)).encode())

    manifest = json.loads(ws.resolve(product.topology).with_suffix(".top.system.json").read_text())
    assert any(name in json.dumps(manifest) and sha in json.dumps(manifest)
               for name, sha in refs.items())
    return payload + delta(event) + delta(manifest)


def test_atom_origin_storage_bounds(ws_ctx):
    sizes = []
    for scale in (1, 10):
        product, _, _ = _water_replay(ws_ctx, combined=True, ionize=True, scale=scale)
        sizes.append(_storage_bytes(ws_ctx, product))
        if scale == 1:
            _call(ws_ctx, "study_create", name="larger-system", description="Repeated solvent")
    assert sizes[0] <= 16 * 1024
    assert sizes[1] - sizes[0] <= 512


def test_atom_origin_maps_are_delivered_only_on_request(ws_ctx, origin_selections):
    import hashlib

    from myrmidon.core.observation import delivered_text, delivery_view

    selection = origin_selections[0]
    built = _origin_build(ws_ctx, selection, "OE2")
    outputs = ((selection, _structure(selection)), (built, built.structure))
    maps = [_mapping(ws_ctx, obs, output) for obs, output in outputs]
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in maps]
    opened = _call(ws_ctx, "study_open")
    status = _call(ws_ctx, "study_status")
    names = {ws_ctx.workspace.relpath(path) for path in maps}
    for obs in (selection, built, opened, status):
        delivered = delivered_text(delivery_view(obs))
        assert all(name not in delivered for name in names | set(hashes))
        assert all(f'"{field}"' not in delivered for field in (
            "atom_mappings", "source_ordinals", "source_start", "target_start"))
        # Equal delivery when map artifact references alone are absent guarantees
        # zero extra tokens for the map listing, independent of tokenizer.
        baseline = obs.model_copy(update={
            "artifacts": [ref for ref in obs.artifacts if ref.path not in names],
            "inputs": [ref for ref in obs.inputs if ref.path not in names]})
        assert delivered == delivered_text(delivery_view(baseline))


def _extraction_check(ws_ctx, _selected, missing):
    import hashlib
    import shutil

    from tests.conftest import ACETONE, GROMACS_FIXTURES, approved_study

    ws = ws_ctx.workspace
    folder = ws.stage("input")
    for name in ("acetone_alone.gro", "acetone_alone.top", "acetone.itp"):
        shutil.copyfile(ACETONE / name, folder / name)
    shutil.copytree(ACETONE / "amber03.ff", folder / "amber03.ff")
    ctx = ws_ctx
    ctx.process.answer("gromacs", "solvate", writes={"-o": ACETONE / "acetone_equilibrated.gro",
                       "-p": ACETONE / "acetone_equilibrated.top"})
    wet = _call(ctx, "gmx_solvate", structure=ws.relpath(folder / "acetone_alone.gro"),
                topology=ws.relpath(folder / "acetone_alone.top"))
    top = next(a.path for a in wet.artifacts if a.role == "topology")
    native = ATOM_ORIGIN.parent / "cpmd"
    ctx.process.answer("gromacs", "grompp", writes={
        "-o": native / "native_state.tpr",
        "-pp": GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top",
        "-po": GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp"})
    ctx.process.answer("gromacs", "dump",
                       stdout=(GROMACS_FIXTURES / "dump_s_solvated.out").read_text())
    approved_study(ctx, _structure(wet), top, [dict(NVT_STAGE, name="md")])
    compiled = _call(ctx, "stage_prepare", stage="md")
    tpr = next(a.path for a in compiled.artifacts if a.role == "tpr")
    for suffix in ("inp", "TRAJECTORY"):
        shutil.copyfile(native / f"native_state.{suffix}", ws.root / f"native.{suffix}")
    # The fixture contains actual collected native frames. Record their submission
    # and collection against the exact TPR produced by the simulated compilation.
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    (ws.root / "clock.out").write_text("TIME STEP FOR IONS: 10.0\n")
    submission = ws.ledger.append(ProvenanceEvent(tool="stage_run", params={"stage": "native"},
        knowledge_refs=["stage:native"], inputs=[
            ArtifactRef.from_path(ws.resolve(tpr), "inputs.tpr", ws.root),
            ArtifactRef.from_path(ws.root / "native.inp", "inputs.cpmd_input", ws.root)]))
    ws.ledger.append(ProvenanceEvent(tool="job_status", knowledge_refs=[f"collects:{submission}"],
        outputs=[ArtifactRef.from_path(ws.root / "native.TRAJECTORY", "qm_trajectory", ws.root),
                 ArtifactRef.from_path(ws.root / "clock.out", "qm_log", ws.root)]))
    extracted = _call(ctx, "snapshot_select", run=f"native@{submission}", frames=[1])
    frame, = extracted.frames
    if missing:
        maps = {_mapping(ctx, extracted, frame[role]) for role in ("geometry", "structure")}
        for path in maps:
            path.unlink()
    for output, ordinals in ((frame["geometry"], (12, 519, 520)),
                             (frame["structure"], (14, 15, 16))):
        for name, ordinal, mm in zip(("OW", "HW1", "HW2"), ordinals, (14, 15, 16), strict=True):
            answer = _origin(ctx, f"SOL#2 {name}", product=extracted, output=output)
            if missing:
                _unknown(answer, "snapshot_select")
                continue
            assert answer["status"] == "created"
            origin, = answer["origins"]
            assert (origin["event"], origin["output"], origin["ordinal"]) == (
                wet.provenance_id, _structure(wet), mm)
            hop = answer["evidence"][0]
            assert (hop["ordinal"], hop["source_ordinal"]) == (ordinal, mm)
            assert hashlib.sha256(ws.resolve(tpr).read_bytes()).hexdigest() in {
                item["sha256"] for item in answer["evidence"]}


def test_atom_origin_reboxing_identical_solvent(ws_ctx):
    product, _, old = _water_replay(ws_ctx, combined=True)
    fresh = _call(ws_ctx, "system_build", rebox_from=old, topology=product.topology,
                  box_type="cubic", distance_nm=1.2, water="spc", neutralize=False)
    ws = ws_ctx.workspace
    prior = ws.resolve(old).read_text().splitlines()[2:-1]
    after = ws.resolve(fresh.structure).read_text().splitlines()[2:-1]
    assert prior == after  # identical coordinates, a different solvent population
    rows, _ = _expanded_mapping(ws_ctx, fresh, fresh.structure)
    assert rows == {**dict(enumerate(range(1, 11), 1)),
                    **dict.fromkeys(range(11, 11 + 3 * _water_count()))}
    for name in ("SOL#1 OW", "SOL#329 HW2"):
        previous = _origin(ws_ctx, name, product=product, output=old)
        changed = _origin(ws_ctx, name, product=fresh, output=fresh.structure)
        assert previous["status"] == changed["status"] == "created"
        before, = previous["origins"]
        now, = changed["origins"]
        assert before["event"] == product.provenance_id
        assert now["event"] == fresh.provenance_id
        assert before != now


@pytest.mark.parametrize("combined", [False, True], ids=["standalone", "combined"])
def test_atom_origin_assembly_translation(ws_ctx, origin_selections, combined):
    from tests.conftest import GROMACS_FIXTURES

    ctx, ws = ws_ctx, ws_ctx.workspace
    selection = origin_selections[0]
    built = _origin_build(ctx, selection, "OE2")
    # A two-atom ligand with the atom order explicitly supplied by its ITP.
    ligand = ws.root / "ligand.gro"
    ligand.write_text("ligand\n2\n    1LIG     C1    1   1.500   1.000   1.000\n"
                      "    1LIG     O1    2   1.600   1.000   1.000\n3 3 3\n")
    itp = ws.root / "ligand.itp"
    itp.write_text("[ moleculetype ]\nLIG 3\n[ atoms ]\n"
                   "1 C 1 LIG C1 1 0.1 12\n2 O 1 LIG O1 1 -0.1 16\n[ bonds ]\n1 2 1\n")
    inputs = {"structure": built.structure, "topology": built.topology,
              "ligands": [{"structure": ligand.name, "itp": itp.name}]}
    # Write a pure translation of the actual input rows, preserving their order.
    stub = ctx.process

    def translated(engine, argv, cwd, stdin, env, timeout):
        if argv[1] == "editconf":
            lines = Path(argv[argv.index("-f") + 1]).read_text().splitlines()
            rows = [row[:20] + "".join(f"{float(row[i:i + 8]) + .2:8.3f}"
                                      for i in (20, 28, 36)) for row in lines[2:-1]]
            stub.answer("gromacs", "editconf", writes={"-o": "\n".join(
                [*lines[:2], *rows, "3 3 3", ""])})
        return stub(engine, argv, cwd, stdin, env, timeout)

    ctx.process = translated
    if combined:
        # Preprocessed topology with the component definition appended and its copy counted.
        text = (ATOM_ORIGIN / "glh.top").read_text().replace("[ system ]", itp.read_text()
                                                           + "\n[ system ]")
        stub.answer("gromacs", "grompp", writes={"-o": "compiled\n", "-pp": text + "LIG 1\n",
                    "-po": GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp"})
        made = _call(ctx, "system_build", **inputs, box_type="cubic", distance_nm=1.2,
                     water="tip3p", solvate=False, neutralize=False)
        assembly = _recorded_output(ctx, made, "complex.gro")
        boxed = made.structure
    else:
        assembled = _call(ctx, "complex_assemble", **inputs)
        assembly = _structure(assembled)
        made = _call(ctx, "gmx_editconf", structure=assembly, box_type="cubic", distance_nm=1.2)
        boxed = _structure(made)
    # Unchanged order can be represented by the existing hash-bound preserves
    # relation or an explicit compact range.
    event = ws.ledger.get(made.provenance_id)
    layout = next(row for row in event.layouts if row["output"] == boxed)
    if layout["relation"] == "preserves":
        import hashlib

        assert layout["source"] == assembly
        digest = hashlib.sha256(ws.resolve(assembly).read_bytes()).hexdigest()
        assert layout["source_sha256"] == digest
    else:
        rows, _ = _expanded_mapping(ctx, made, boxed)
        assert rows == dict(enumerate(range(1, 10), 1))
    assembly_product = made if combined else assembled
    rows, _ = _expanded_mapping(ctx, assembly_product, assembly)
    assert rows == dict(enumerate([*range(1, 8), 1, 2], 1))
    for atom, row in zip(OXYGENS, (3, 2), strict=True):
        _exact(ctx, _origin(ctx, atom, product=made, output=boxed), _deposit_rows()[0][row - 1],
               selection.provenance_id, built.provenance_id)
    # Both component inputs must be recoverable, even for an imported atom with
    # no deposit. The first gap is at the imported ligand, past the assembly.
    answer = _origin(ctx, "LIG#1 C1", product=made, output=boxed)
    assert answer["status"] == "unknown"
    assert any(hop.get("source_ordinal") == 1 and hop.get("source") == ligand.name
               for hop in answer["evidence"])
    assert assembly != boxed


def test_atom_origin_gate_baseline(ws_ctx, origin_selections):
    """The known two-core booking and ceiling outcomes apply with or without ancestry."""
    from myrmidon.core import mandate as mandates

    ctx = ws_ctx
    built = _origin_build(ctx, origin_selections[0], "OE2")
    _approve_origin_runs(ctx, [built])
    _call(ctx, "stage_prepare", stage="md")
    before = mandates.read_mandate(ctx.workspace).digest
    ctx.person = None
    for minutes, allowed in ((1, True), (150001, False)):
        result = REGISTRY.call("stage_run", ctx, {"stage": "md", "cores": 2,
                               "walltime_min": minutes, "preview": True})
        assert result.ok is allowed, result.summary
        if not allowed:
            assert any(f.id == "MANDATE_CEILING" for f in result.findings)
    event = ctx.workspace.ledger.get(built.provenance_id)
    maps = {ctx.workspace.root / row["mapping"] for row in event.layouts if row.get("mapping")}
    for path in maps:
        path.unlink()
    refused = REGISTRY.call("stage_run", ctx, {"stage": "md", "cores": 2,
                            "walltime_min": 150001})
    assert not refused.ok and refused.error.code == "MANDATE_CEILING"
    job, done = _run_stage(ctx, "md", cores=2, walltime_min=1)
    assert done.ok
    assert job.core_h_estimate == .034  # ceil(2 cores * 1 minute / 60 * 1000) / 1000
    assert mandates.read_mandate(ctx.workspace).digest == before


@pytest.mark.parametrize("check,options", [
    pytest.param(_selection_check, {}, id="selection"),
    pytest.param(_build_check, {}, id="build"),
    pytest.param(_run_check, {}, id="runs"),
    *[pytest.param(_solvation_check, {"combined": combined}, id=f"solvation-{combined}")
      for combined in (False, True)],
    *[pytest.param(_replacement_check, {"combined": combined}, id=f"replacement-{combined}")
      for combined in (False, True)],
    *[pytest.param(_extraction_check, {"missing": missing}, id=f"extraction-missing-{missing}")
      for missing in (False, True)],
])
def test_atom_origin(ws_ctx, origin_selections, check, options):
    check(ws_ctx, origin_selections, **options)


def test_atom_origin_all_manifest_storage_bounds(ws_ctx):
    """Count the map files and all their ledger and manifest references."""
    import json

    sizes = []
    for scale in (1, 10):
        if scale != 1:
            _call(ws_ctx, "study_create", name="larger-system", description="Repeated solvent")
        product, _, _ = _water_replay(ws_ctx, combined=True, ionize=True, scale=scale)
        ws = ws_ctx.workspace
        event = next(record for line in ws.ledger.path.read_text().splitlines()
                     if (record := json.loads(line))["event_id"] == product.provenance_id)
        refs = {ref["path"] for ref in event["outputs"] if ref["role"] == "atom_mapping"}
        refs.update(row["mapping"] for row in event["layouts"] if row.get("mapping"))
        assert refs

        def without_maps(value, refs=refs):
            if isinstance(value, dict):
                return {k: without_maps(v, refs) for k, v in value.items()
                        if k not in ("mapping", "mapping_sha256", "atom_mappings")}
            if isinstance(value, list):
                return [without_maps(row, refs) for row in value
                        if not (isinstance(row, dict) and row.get("path") in refs)]
            return value

        def delta(record, *, indent=None):
            return (len(json.dumps(record, indent=indent).encode())
                    - len(json.dumps(without_maps(record), indent=indent).encode()))

        manifests = [json.loads(path.read_text()) for path in ws.root.rglob("*.system.json")]
        owners = [record for record in manifests
                  if any(name in json.dumps(record) for name in refs)]
        assert owners
        sizes.append(sum((ws.root / name).stat().st_size for name in refs)
                     + delta(event) + sum(delta(record, indent=1) for record in owners))
    assert sizes[0] <= 16 * 1024, sizes
    assert sizes[1] - sizes[0] <= 512, sizes


def _check_complete_maps(ctx, operations):
    """Count target rows from coordinates, independently of the map's own counts."""
    import json
    from collections import Counter
    from types import SimpleNamespace

    ws = ctx.workspace
    events = [event for event in ws.ledger.events() if event.tool in operations and event.ok]
    assert {event.tool for event in events} == set(operations)
    for event in events:
        product = SimpleNamespace(provenance_id=event.event_id)
        outputs = {ref.path for ref in event.outputs if ref.role in {"structure", "geometry"}}
        assert outputs
        recorded = {ref.path for ref in event.outputs if ref.role == "atom_mapping"}
        referenced = {row["mapping"] for row in event.layouts if row.get("mapping")}
        assert recorded == referenced and recorded, event.tool
        for name in recorded:
            payload = json.loads(ws.resolve(name).read_text())
            targets = [row["target"]["path"] for row in payload["targets"]]
            assert targets and len(targets) == len(set(targets)) and set(targets) <= outputs
        for output in outputs:
            path = _mapping(ctx, product, output)
            payload = json.loads(path.read_text())
            target, = [row for row in payload["targets"] if row["target"]["path"] == output]
            atoms = ws.resolve(output).read_text().splitlines()
            if Path(output).suffix == ".pdb":
                count = sum(row.startswith(("ATOM  ", "HETATM")) for row in atoms)
            elif Path(output).suffix == ".gro":
                count = int(atoms[1])
                assert count == len(atoms[2:-1])
            else:  # CPMD GEOMETRY has one coordinate row per atom.
                count = len(atoms)
            covered = Counter()
            for block in target.get("ranges", []):
                source_count = block.get("parent", payload)["source_atoms"]
                for copy in range(block["count"]):
                    for offset in block["offsets"]:
                        ordinal = block["target_start"] + copy * block["target_stride"] + offset
                        covered[ordinal] += 1
                        if block["source_start"] is not None:
                            source = block["source_start"] + copy * block["source_stride"] + offset
                            assert 1 <= source <= source_count, (event.tool, output, source)
            for ordinal, source in target.get("exceptions", []):
                assert source is None or source > 0
                covered[ordinal] += 1
            covered.update(target.get("added", []))
            assert count > 0 and covered == Counter(range(1, count + 1)), (
                event.tool, output, count, sum(covered.values()),
                sorted(set(range(1, count + 1)) - covered.keys())[:10])


def test_atom_origin_complete_maps_and_gate_equivalence(ws_ctx, origin_selections):
    from myrmidon.core import mandate as mandates
    from myrmidon.execution.jobs import existing_jobstore, spent_under_mandates

    ctx = ws_ctx
    stub = ctx.process
    for combined in (False, True):
        test_atom_origin_assembly_translation(ctx, origin_selections, combined)
        ctx.process = stub
    _check_complete_maps(ctx, {"structure_select", "system_build", "complex_assemble"})

    for combined in (False, True):
        _call(ctx, "study_create", name=f"solvent-{combined}", description="Solvent replacement")
        _water_replay(ctx, combined=combined, ionize=True)
        operations = {"system_build"} if combined else {"gmx_solvate", "gmx_genion"}
        _check_complete_maps(ctx, operations)
    _call(ctx, "study_create", name="rebox", description="Replace solvent")
    test_atom_origin_reboxing_identical_solvent(ctx)
    _check_complete_maps(ctx, {"system_build"})
    _call(ctx, "study_create", name="extraction", description="Extract collected frames")
    _extraction_check(ctx, None, missing=False)
    _check_complete_maps(ctx, {"gmx_solvate", "snapshot_select"})

    def gate_outcome(with_maps):
        _call(ctx, "study_create", name=f"gate-{with_maps}", description="Admission and spend")
        ws = ctx.workspace
        (ws.root / "deposit.pdb").write_bytes((ATOM_ORIGIN / "deposit.pdb").read_bytes())
        selection = _call(ctx, "structure_select", structure="deposit.pdb", chains=["A"],
                          keep=["A:HOH187"], mutations=["A:GLU35->GLH"],
                          proton_on=["A:GLU35:OE2"], build_missing_atoms=False,
                          protein_output="OE2.pdb")
        built = _origin_build(ctx, selection, "OE2")
        maps = {ws.root / row["mapping"] for event in ws.ledger.events()
                for row in event.layouts if row.get("mapping")}
        assert maps and all(path.is_file() for path in maps)
        if not with_maps:
            for path in maps:
                path.unlink()
        inputs = (ws.resolve(built.structure).read_bytes(), ws.resolve(built.topology).read_bytes())
        _approve_origin_runs(ctx, [built])
        _call(ctx, "stage_prepare", stage="md")
        digest = mandates.read_mandate(ws).digest
        ctx.person = None

        def decision(result):
            return (result.ok, result.error.code if result.error else None,
                    sorted(f.id for f in result.findings))

        prior = spent_under_mandates(ws, mandates.approved_digests(ws),
                                     ctx.backend, ctx.config.compute)
        previews = [decision(REGISTRY.call("stage_run", ctx, {
            "stage": "md", "cores": 2, "walltime_min": minutes, "preview": True}))
            for minutes in (1, 150001)]
        refused = REGISTRY.call("stage_run", ctx, {
            "stage": "md", "cores": 2, "walltime_min": 150001})
        job, done = _run_stage(ctx, "md", cores=2, walltime_min=1)
        assert done.ok, done.summary
        record = existing_jobstore(ws).get(job.job_id)
        spend = spent_under_mandates(ws, mandates.approved_digests(ws),
                                     ctx.backend, ctx.config.compute)
        assert mandates.read_mandate(ws).digest == digest
        ctx.person = "researcher"
        return (inputs, previews, decision(refused), job.core_h_estimate,
                record.meta.get("core_h_billed"), prior, spend)

    assert gate_outcome(True) == gate_outcome(False)


class LegacyLedgerChanged(AssertionError):
    """The legacy ledger's saved bytes differ after reopening."""


@pytest.mark.xfail(strict=True, raises=LegacyLedgerChanged,
                   reason="study_open appends an event to the legacy ledger")
def test_atom_origin_disk_round_trips(ws_ctx, legacy_origin_records):
    """Reopen each study in a new interpreter, with only its saved run reference."""
    import json
    import subprocess
    import sys

    def reopen(root, run):
        result = subprocess.run([sys.executable, "-c", """
import json
import sys
from pathlib import Path
from tests.conftest import ENGINES, fixture_sets
from tests.workflow.test_stages import _call, _origin, OXYGENS
from myrmidon.config import MyrmidonConfig
from myrmidon.core.tool import ToolContext
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.server.tool_session import register_tools

root, run = sys.argv[1:]
register_tools()
ctx = ToolContext(config=MyrmidonConfig(studies_root=Path(root).parent),
                  workspace=None, backend=SimulatedBackend(), engines=ENGINES,
                  inputsets=fixture_sets())
_call(ctx, "study_open", path=root)
print(json.dumps(_origin(ctx, OXYGENS[0], run=run)))
""", str(root), run], cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    ctx = ws_ctx
    root = ctx.workspace.root
    ledger_path = ctx.workspace.ledger.path
    _unknown(_origin(ctx, OXYGENS[0], run="md@ev-old-run"), "stage_run")
    assert {path: path.read_bytes() for path in legacy_origin_records} == legacy_origin_records
    ctx.workspace = None
    _unknown(reopen(root, "md@ev-old-run"), "stage_run")
    legacy_after = {path: path.read_bytes() for path in legacy_origin_records}

    _call(ctx, "study_create", name="mapped-study", description="Deposited oxygen")
    ws = ctx.workspace
    (ws.root / "deposit.pdb").write_bytes((ATOM_ORIGIN / "deposit.pdb").read_bytes())
    selected = _call(ctx, "structure_select", structure="deposit.pdb", chains=["A"],
                     keep=["A:HOH187"], mutations=["A:GLU35->GLH"],
                     proton_on=["A:GLU35:OE2"], build_missing_atoms=False)
    built = _origin_build(ctx, selected, "OE2")
    _approve_origin_runs(ctx, [built])
    _, job, _ = _origin_run(ctx, built)
    run = f"md@{job.provenance_id}"
    answer = _origin(ctx, OXYGENS[0], run=run)
    _exact(ctx, answer, _deposit_rows()[0][2], selected.provenance_id,
           built.provenance_id, job.provenance_id)
    root = ws.root
    ctx.workspace = None
    reopened = reopen(root, run)
    assert reopened["status"] == "exact"
    assert reopened["origins"] == answer["origins"]
    for path in legacy_origin_records:
        if path != ledger_path:
            assert legacy_after[path] == legacy_origin_records[path]
    if legacy_after[ledger_path] != legacy_origin_records[ledger_path]:
        raise LegacyLedgerChanged(f"Legacy ledger: {len(legacy_origin_records[ledger_path])} "
                                  f"to {len(legacy_after[ledger_path])} bytes")
