"""Coupled studies through the stage tools, on the mock engines: what a stage compiles on, what it
starts from, how it continues, and what a run leaves."""

import time
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.mimic.cpmd_input import get_keyword, parse_cpmd

ACETONE_GRO = Path(__file__).parents[1] / "fixtures" / "acetone" / "acetone_stageA_entry.gro"


def _select_qm(ws_ctx):
    ws = ws_ctx.workspace
    stage = ws.stage("prep")
    for name in ("acetone_stageA_entry.top", "acetone.itp"):  # prepqm sums its charges
        (stage / name.replace("acetone_stageA_entry", "topol")).write_text(
            (ACETONE_GRO.parent / name).read_text())
    # a real acetone: the mock prepqm selects from the coordinates it is given
    (stage / "conf.gro").write_text(ACETONE_GRO.read_text())
    return REGISTRY.call(
        "qm_region",
        ws_ctx,
        {
            "topology": ws.relpath(stage / "topol.top"),
            "coords": ws.relpath(stage / "conf.gro"),
            "selections": ["add resname is ACT"],
            "padding_nm": 0.4,
        },
    )


def _coupled_stage(ws_ctx, name="run", **over):
    """A prepared coupled stage under an approved mandate, of 5 steps."""
    from tests.conftest import REGION, coupled_study

    coupled_study(ws_ctx, [{"name": name, "kind": "dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 5, "qm_region": REGION, **over}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": name})
    assert prepared.ok, prepared.summary
    return name


def _wait(ctx, job_id, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = REGISTRY.call("job_status", ctx, {"job_id": job_id})
        if st.state in ("COMPLETED", "FAILED", "CANCELLED"):
            return st
        time.sleep(0.1)
    raise AssertionError("mimic job never finished")


# (total charge, multiplicity, MULTIPLICITY written, LSD written, the researcher's lock).
# CPMD accepts MULTIPLICITY only in a spin-polarised run, so a closed shell omits it — and the
# confirmed value still travels in the sidecar the run gate reads. A charge the neutral
# acetone does not carry runs only on a decision that locks the charge, in any of its forms;
# none, or a lock on the region that states no charge, stops the stage.
SPIN = [(-1, 1, None, False, {"run.qm_region.charge": -1}),
        (-1, 1, None, False, {"*.qm_region.charge": -1}),
        (0, 2, "2", True, {}),
        (-1, 1, "QM_CHARGE_DISAGREES", None, {}),
        (-1, 1, "QM_CHARGE_DISAGREES", None, {"run.qm_region": {"multiplicity": 1}})]


@pytest.mark.parametrize("charge,multiplicity,written,lsd,locks", SPIN)
def test_a_stage_writes_the_charge_and_the_spin_cpmd_will_accept(ws_ctx, charge, multiplicity,
                                                                 written, lsd, locks):
    import json

    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [{"name": "run", "kind": "dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 50, "qm_region": {
                                "components": ["solute"], "charge": charge,
                                "multiplicity": multiplicity}}],
                  decisions_yours=[{"said": "the researcher's", "locks": locks}] if locks
                  else [])
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "run"})
    if lsd is None:
        assert obs.error.code == written
        return
    assert obs.ok, obs.summary
    out = obs.files["cpmd_input"]
    sections = parse_cpmd((ws_ctx.workspace.root / out).read_text())
    assert get_keyword(sections["SYSTEM"], "CHARGE") == str(charge)
    assert get_keyword(sections["SYSTEM"], "MULTIPLICITY") == written
    assert any(line.strip() == "LSD" for line in sections["CPMD"]) is lsd
    assert get_keyword(sections["CPMD"], "MAXSTEP") == "50"
    meta = json.loads((ws_ctx.workspace.root / (out + ".myrmidon.json")).read_text())
    assert (meta["charge"], meta["multiplicity"]) == (charge, multiplicity)


# --- segment chains: a continuation restarts from its predecessor -------------------


def _select(ws_ctx, selections):
    ws = ws_ctx.workspace
    stage = ws.stage("prep")
    for name in ("acetone_stageA_entry.top", "acetone.itp"):  # prepqm sums its charges
        (stage / name.replace("acetone_stageA_entry", "topol")).write_text(
            (ACETONE_GRO.parent / name).read_text())
    (stage / "conf.gro").write_text(ACETONE_GRO.read_text())
    return REGISTRY.call("qm_region", ws_ctx, {
        "topology": ws.relpath(stage / "topol.top"), "coords": ws.relpath(stage / "conf.gro"),
        "selections": selections, "padding_nm": 0.4})


WHOLE, CUT = ["add resname is ACT"], ["add resname is ACT", "delete name is O1"]

# (the selection, the charge the mock's topology rounds it to, the multiplicity the stage
# states, what the selection leaves decided, and what is noticed). The selected atoms' topology
# charges decide the charge when they sum to an integer; the electron count decides the
# multiplicity when it is even and no open-shell metal is in the region (acetone: 32 electrons).
# A value the researcher stated is taken as given, and one its electrons cannot have is said.
SPIN_STATE = [
    (WHOLE, 0, 1, 1, None),
    (WHOLE, 0, 2, 1, "QM_MULTIPLICITY_PARITY"),
    (CUT, 1, None, None, None),  # prepqm rounded a non-integer sum: neither is decided
]


@pytest.mark.parametrize("selections,declared,stated,derived,noticed", SPIN_STATE)
def test_a_qm_charge_and_multiplicity_are_derived_or_left_open(ws_ctx, selections, declared,
                                                               stated, derived, noticed):
    from tests.conftest import coupled_study

    obs = _select(ws_ctx, selections)
    assert obs.ok, obs.summary
    assert (obs.declared_charge, obs.derived_multiplicity) == (declared, derived)
    if noticed is None:
        return
    coupled_study(ws_ctx, [{"name": "run", "kind": "dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 5, "qm_region": {
                                "components": ["solute"], "charge": declared,
                                "multiplicity": stated}}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "run"})
    assert prepared.ok and noticed in {f.id for f in prepared.findings}, prepared.summary


def test_a_restarted_segment_hashes_the_restart_it_stages(ws_ctx):
    """What the node reads of a continued stage includes the restart staged into its directory,
    found in the ledger: an edit to the staged copy while the job waits is seen at collection."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.execution.jobs import existing_jobstore

    region = {"regime": "qmmm", "ensemble": "NVE", "steps": 5, "qm_region": REGION}
    coupled_study(ws_ctx, [{"name": "first", "kind": "dynamics", **region},
                           {"name": "second", "kind": "dynamics", **region}])
    for name in ("first", "second"):
        assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": name}).ok
    first = REGISTRY.call("stage_run", ws_ctx, {"stage": "first"})
    assert first.ok, first.summary
    _wait(ws_ctx, first.job_id)
    second = REGISTRY.call("stage_run", ws_ctx, {"stage": "second"})
    assert second.ok, second.summary
    spec = existing_jobstore(ws_ctx.workspace).get(second.job_id).spec
    assert any(p.endswith("RESTART") for p in spec.receipt_inputs), spec.receipt_inputs


# -- what a stage starts from ---------------------------------------------------------------


MD = {"name": "md", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 100}


def _qmmm(name, **over):
    from tests.conftest import REGION

    return {"name": name, "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE", "steps": 10,
            "qm_region": REGION, **over}


def _ran(ctx, stage, prepare=None, **run):
    """A stage prepared and run to its end: its submission."""
    from tests.conftest import prepare_and_run, wait_for

    _, submitted = prepare_and_run(ctx, stage, prepare, **run)
    done = wait_for(ctx, submitted.job_id)
    assert done.ok, done.summary
    return submitted


def _left(ctx, stage, role="structure"):
    from myrmidon.core.lineage import stage_run

    return next(a.path for a in stage_run(ctx.workspace, stage)[0] if a.role == role)


def _select_on(ctx, coords, selection="add resname is ACT", **over):
    selected = REGISTRY.call("qm_region", ctx, {
        "topology": "01_input/acetone_equilibrated.top", "coords": coords,
        "selections": [selection], "padding_nm": 0.4, **over})
    assert selected.ok, selected.summary
    return selected


def test_a_coupled_stage_compiles_on_the_coordinates_its_region_was_selected_on(ws_ctx):
    """After a classical run the region has to be selected again: naming the run's structure is
    no way round that, the render reads the new selection, and other atoms are not approved."""
    from tests.conftest import coupled_study

    from myrmidon.core.mandate import read_mandate
    from myrmidon.tools.inputsets import system_file

    coupled_study(ws_ctx, [MD, _qmmm("first")])
    _ran(ws_ctx, "md")
    left = _left(ws_ctx, "md")
    for named in ({}, {"structure": left}):
        refused = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first", **named})
        assert refused.error.code == "QM_REGION_ON_OTHER_COORDINATES"
    selected = _select_on(ws_ctx, left)
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert prepared.ok, prepared.summary
    held = read_mandate(ws_ctx.workspace)
    assert system_file(ws_ctx, held, "cpmd_input") == next(
        a.path for a in selected.artifacts if a.role == "cpmd_input")
    run = REGISTRY.call("stage_run", ws_ctx, {"stage": "first", "preview": True})
    assert run.ok, run.summary
    _select_on(ws_ctx, left,
               selections=["add resname is ACT", "add resid is 2"])
    other = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert other.error.code == "QM_SELECTION_NOT_APPROVED"


def test_a_stage_restarting_a_coupled_one_takes_its_coordinates_from_the_restart(ws_ctx):
    """c follows b, whose region was selected on a later frame: c reads b's restart, so what the
    latest selection read says nothing about it."""
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [_qmmm("a"), _qmmm("b"), _qmmm("c")])
    _ran(ws_ctx, "a")
    left = _left(ws_ctx, "a")
    _select_on(ws_ctx, left)
    _ran(ws_ctx, "b", {"structure": left})
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "c"})
    assert prepared.ok, prepared.summary


def test_a_classical_stage_after_a_coupled_one_compiles_on_what_that_left(ws_ctx):
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [_qmmm("hot"), MD])
    _ran(ws_ctx, "hot")
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"}).ok
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "stage_prepare"][-1]
    assert _left(ws_ctx, "hot") in {i.path for i in event.inputs}


@pytest.mark.parametrize("own", [MD, _qmmm("md")], ids=["classical", "coupled"])
def test_a_stage_that_starts_from_itself_runs_afresh_until_it_has_a_run(ws_ctx, own):
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [{**own, "starts_from": "md"}])
    _ran(ws_ctx, "md")
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "md", "extend_ps": 1.0,
                                                  "preview": True})
    assert goes_on.ok, goes_on.summary
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "stage_run"][-1]
    assert event.params["continue_run"] is True


def test_a_stage_reads_the_region_selected_for_it(ws_ctx):
    """Two selections a mandate holds, each read by the stage it was made for."""
    from myrmidon.core.mandate import read_mandate
    from myrmidon.tools.dataset import DatasetCollectParams
    from myrmidon.tools.inputsets import system_file

    call, mandates = _study_before_selecting(ws_ctx, [_qmmm("one"), _qmmm("two", starts_from="")])
    gro = "01_input/acetone_equilibrated.gro"
    assert not REGISTRY.call("qm_region", ws_ctx, {
        "topology": "01_input/acetone_equilibrated.top", "coords": gro, "padding_nm": 0.4,
        "components": ["cofactor"]}).ok  # no part of this system
    one = _select_on(ws_ctx, gro, stage="one", selections=[], components=["ligand", "ACT"])
    assert [e for e in ws_ctx.workspace.ledger.events() if e.tool == "qm_region"][-1].params[
        "selections"] == ["add id >= 1 and id <= 10"]  # by its atoms, each once
    assert one.qm_atoms == 10
    two = _select_on(ws_ctx, gro, stage="two",
                     selections=["add resname is ACT", "add resid is 2"])
    picks = {name: {a.role: a.path for a in obs.artifacts}
             for name, obs in (("one", one), ("two", two))}
    call["system_files"] += [{"path": picks[n]["qm_selection"], "kind": "qm_selection"}
                             for n in picks]
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok, written.summary
    held = read_mandate(ws_ctx.workspace)
    mandates.record_approval(ws_ctx.workspace, held, approver="researcher", via="terminal")
    for name in picks:
        prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": name})
        assert prepared.ok, prepared.summary
        assert system_file(ws_ctx, held, "cpmd_input", name) == picks[name]["cpmd_input"]
        collecting = DatasetCollectParams(stage=name).sized(ws_ctx)
        assert collecting.selection == picks[name]["qm_selection"]


def test_a_mandates_own_input_is_not_replaced_by_a_selection(ws_ctx):
    """A file the researcher named stands, whatever a selection wrote; a classical stage's
    compile takes the same index; and a fit reads no coupled input, so its region is on no
    coordinates of its own."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.core.mandate import read_mandate
    from myrmidon.tools.inputsets import system_file

    coupled_study(ws_ctx, [MD, {"name": "fit", "kind": "parameter_fit", "qm_region": REGION}])
    _ran(ws_ctx, "md")
    fit = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "fit",
                                                  "overrides": {"stride": "[0,10,1]"}})
    assert fit.ok, fit.summary
    held = read_mandate(ws_ctx.workspace)
    mine = ws_ctx.workspace.stage("mine") / "mine.ndx"
    mine.write_text("[ System ]\n1\n")
    named = held.model_copy(deep=True)
    named.system.files = [f for f in named.system.files if f.kind != "index"] + [
        type(named.system.files[0])(path=ws_ctx.workspace.relpath(mine), kind="index")]
    assert system_file(ws_ctx, named, "index") == ws_ctx.workspace.relpath(mine)


def test_a_continuation_asks_only_what_is_left_of_the_stage(ws_ctx, monkeypatch):
    """A restarted log counts from one, so two runs killed at 30 steps of 1000 leave 970, then
    940, not 970 twice, and each resumes from the last STORE; its walltime is booked for
    those steps."""
    from tests.conftest import coupled_study, wait_for

    from myrmidon.core.lineage import stage_left
    from myrmidon.engines.mimic.cpmd_input import keyword_value
    from myrmidon.knowledge import stage as pricing

    booked: list[int] = []
    priced = pricing.qm_walltime

    def booking(**kw):
        booked.append(kw["steps"])
        return priced(**kw)

    killed = (Path(__file__).parents[1] / "fixtures" / "cpmd" / "mimic_heating_berendsen.out"
              ).read_text()
    coupled_study(ws_ctx, [_qmmm("a", steps=1000)])
    _ran(ws_ctx, "a", {"overrides": {"&CPMD/STORE": "10"}})

    def killed_again():
        log = next(a.path for a in stage_left(ws_ctx.workspace, "a") if a.role == "qm_log")
        ws_ctx.workspace.resolve(log).write_text(killed)
        submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "a", "continue_run": True})
        assert submitted.ok, submitted.summary
        wait_for(ws_ctx, submitted.job_id)
        return int(keyword_value(parse_cpmd(Path(submitted.command[1]).read_text()),
                                 "&CPMD/MAXSTEP"))

    monkeypatch.setattr(pricing, "qm_walltime", booking)
    assert [killed_again(), killed_again()] == [970, 940] == booked


def test_a_continued_ramp_climbs_on_from_where_the_run_reached(ws_ctx):
    """Its thermostat too: the first values would pull a run at 95 K back to where it started."""
    from tests.conftest import coupled_study

    from myrmidon.core.lineage import stage_left
    from myrmidon.engines.mimic.cpmd_input import keyword_value
    from myrmidon.engines.mimic.diagnostics import cpmd_facts

    ramp = {"start_k": 50, "to_k": 300, "rate_k_per_au": 0.01}
    coupled_study(ws_ctx, [_qmmm("hot", steps=2000, ensemble="NVT", temperature_k=ramp)])
    _ran(ws_ctx, "hot")
    log = next(a.path for a in stage_left(ws_ctx.workspace, "hot") if a.role == "qm_log")
    reached = cpmd_facts(ws_ctx.workspace.resolve(log).read_text())["final_temperature_k"]
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "hot", "continue_run": True,
                                                  "extend_ps": 1.0})
    assert goes_on.ok, goes_on.summary
    sections = parse_cpmd(Path(goes_on.command[1]).read_text())
    assert float(keyword_value(sections, "&CPMD/TEMPERATURE RAMP").split()[0]) == reached
    assert keyword_value(sections, "&CPMD/TEMPERATURE RAMP").split()[1] == "300"
    assert float(keyword_value(sections, "&CPMD/BERENDSEN IONS").split()[0]) == reached


def test_a_coupled_stage_continues_from_its_restart(ws_ctx):
    """A fresh stage continues from the restart it left, reads it, and runs a stated length at
    the input's time step. With no length, a stage that reached every step has nothing left."""
    from tests.conftest import coupled_study, wait_for

    from myrmidon.engines.mimic.cpmd_input import has_keyword, keyword_value
    from myrmidon.knowledge.stage import PS_PER

    coupled_study(ws_ctx, [_qmmm("a")])
    _ran(ws_ctx, "a")
    finished = REGISTRY.call("stage_run", ws_ctx, {"stage": "a", "continue_run": True})
    assert finished.error.code == "STAGE_NOTHING_TO_CONTINUE"
    submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "a", "continue_run": True,
                                                    "extend_ps": 1.0})
    assert submitted.ok, submitted.summary
    run_input = Path(submitted.command[1])
    sections = parse_cpmd(run_input.read_text())
    assert has_keyword(sections["CPMD"], "RESTART")
    assert (run_input.parent / "RESTART").is_file()
    step_au = float(keyword_value(sections, "&CPMD/TIMESTEP"))
    assert int(keyword_value(sections, "&CPMD/MAXSTEP")) == round(1.0 / (step_au * PS_PER["au"]))
    assert _harness_lines_unedited(ws_ctx, run_input)
    assert wait_for(ws_ctx, submitted.job_id).ok
    _measured_over_both_segments(ws_ctx, "a")


def _measured_over_both_segments(ctx, stage):
    """A continued stage is measured over every segment: the join is a call of its own, each
    segment's trajectory its input, and what it wrote is the stage's."""
    from myrmidon.core.lineage import lineage, stage_segments
    from myrmidon.engines.mimic.diagnostics import cpmd_facts
    from myrmidon.tools.join import segment_trajectory

    segments = [segment_trajectory(written) for _, written, _ in stage_segments(
        ctx.workspace, stage)]
    assert len(set(segments)) == 2
    measured = REGISTRY.call("observable_measure", ctx, {
        "stage": stage, "property": "rmsd", "selection": "resname ACT", "unwrap": True})
    assert measured.ok, measured.summary
    # a run input the reader cannot take is measured on the structure the stage was prepared
    # on, written with the run input's bonds, so its molecules are made whole
    assert "DELIVERABLE_STRUCTURE_FOR_TPR" in {f.id for f in measured.findings}
    join = [e for e in ctx.workspace.ledger.events() if e.tool == "trajectory_join"][-1]
    assert [i.path for i in join.inputs] == segments
    joined = join.outputs[0]
    measure = [e for e in ctx.workspace.ledger.events() if e.tool == "observable_measure"][-1]
    assert joined.sha256 in {i.sha256 for i in measure.inputs}
    assert lineage(ctx.workspace).stages_behind(joined.sha256) == {stage}
    logs = [next(a.path for a in written if a.role == "qm_log")
            for _, written, _ in stage_segments(ctx.workspace, stage)]
    diagnosed = REGISTRY.call("run_diagnose", ctx, {"stage": stage})
    assert (diagnosed.segments, diagnosed.stage_md_steps) == (2, sum(
        cpmd_facts(ctx.workspace.resolve(log).read_text())["md_steps_completed"]
        for log in logs))
    # and so is one named outright, with the atoms its engine writes from the first frame
    tpr = next(i.path for i in stage_segments(ctx.workspace, stage)[-1][2]
               if i.role.split(".")[-1] == "tpr")
    named = REGISTRY.call("observable_measure", ctx, {
        "structure": tpr, "trajectory": segments[0],
        "metric": "rmsd", "selection": "resname ACT", "unwrap": True})
    assert named.ok, named.summary
    assert "TRAJECTORY_STRUCTURE_WRITTEN" in {f.id for f in named.findings}


def test_a_run_belongs_to_the_stage_it_was_submitted_for(ws_ctx):
    """Two stages may compile to the same bytes: a run of one is still no run of the other."""
    from tests.conftest import coupled_study

    from myrmidon.core.lineage import lineage, stage_files, stage_runs, stages_run

    gro = {"structure": "01_input/acetone_equilibrated.gro"}
    coupled_study(ws_ctx, [{**MD, "name": "one"}, {**MD, "name": "two", "starts_from": ""}])
    _ran(ws_ctx, "one", gro)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "two", **gro}).ok
    workspace = ws_ctx.workspace
    assert workspace.resolve(stage_files(workspace, "one")["tpr"]).read_text() == (
        workspace.resolve(stage_files(workspace, "two")["tpr"]).read_text())
    assert stage_runs(workspace, "one") and not stage_runs(workspace, "two")
    assert stages_run(workspace) == {"one"}
    written = next(a for a in stage_runs(workspace, "one")[0][0] if a.role == "trajectory")
    assert lineage(workspace).stages_behind(written.sha256) == {"one"}


def test_a_stage_starting_from_itself_tries_again_after_a_first_run_that_left_nothing(
        ws_ctx, monkeypatch):
    from tests.conftest import coupled_study, prepare_and_run, wait_for

    coupled_study(ws_ctx, [{**MD, "starts_from": "md"}])
    monkeypatch.setenv("MOCK_GMX_FAIL", "lincs")
    _, failed = prepare_and_run(ws_ctx, "md")
    assert not wait_for(ws_ctx, failed.job_id).ok
    monkeypatch.delenv("MOCK_GMX_FAIL")
    again = REGISTRY.call("stage_run", ws_ctx, {"stage": "md"})
    assert again.ok, again.summary


def test_single_points_over_frames_run_as_a_probe_then_one_batch(ws_ctx):
    """A coupled single point whose scan names frames: the probe computes the first frame
    alone, one job then computes every frame no run has, each partitioned by prepqm inside the
    job, and the dataset is collected from all of them."""
    from tests.conftest import REGION, coupled_study, wait_for

    from myrmidon.engines.mimic.batch import frames_done

    reference = {"name": "reference", "kind": "single_point", "regime": "qmmm",
                 "starts_from": "md", "scan": {"parameter": "frames", "values": [0, 1, 2]},
                 "qm_region": REGION}
    held = coupled_study(ws_ctx, [{**MD, "sampling_ps": 0.025}, reference])
    _ran(ws_ctx, "md")
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "reference"})
    assert prepared.ok, prepared.summary
    for frames in ([0], []):
        submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "reference", "frames": frames})
        assert submitted.ok, submitted.summary
        if not frames:  # the frames a running job computes are taken
            beside = REGISTRY.call("stage_run", ws_ctx, {"stage": "reference"})
            assert beside.error.code == "STAGE_NOTHING_TO_RUN"
        done = wait_for(ws_ctx, submitted.job_id, seconds=60)
        assert done.ok, f"{done.summary}\n{done.log_tail or ''}"
    assert frames_done(ws_ctx, held.method.stage("reference")) == {0, 1, 2}
    for frames, code in (([], "STAGE_NOTHING_TO_RUN"), ([7], "STAGE_FRAMES_NOT_SCANNED")):
        again = REGISTRY.call("stage_run", ws_ctx, {"stage": "reference", "frames": frames})
        assert again.error.code == code
    collected = REGISTRY.call("dataset_collect", ws_ctx, {"stage": "reference"})
    assert collected.ok, collected.summary
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "dataset_collect"][-1]
    assert len([i for i in event.inputs if i.role.startswith("fmdata")]) == 3


# how a coupled stage is told of the snapshot it starts from
SNAPSHOT_AS = [lambda path: {"snapshot": path}, lambda path: {"inputs": {"geometry": path}}]


@pytest.mark.parametrize("named", SNAPSHOT_AS, ids=["snapshot", "inputs"])
def test_a_coupled_snapshot_is_what_the_next_stage_reads(ws_ctx, named):
    """Cut from a run of this study it passes the gate and CPMD reads it; another's is refused."""
    from tests.conftest import coupled_study

    from myrmidon.engines.mimic.cpmd_input import has_keyword

    coupled_study(ws_ctx, [_qmmm("a"), _qmmm("b")])
    _ran(ws_ctx, "a")
    cut = REGISTRY.call("snapshot_select", ws_ctx, {"stage": "a", "target_temperature_k": 0.5})
    assert cut.ok, cut.summary
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "b"}).ok
    stranger = ws_ctx.workspace.stage("elsewhere") / "GEOMETRY"
    stranger.write_text(" 2 2 2 0 0 0\n")
    refused = REGISTRY.call("stage_run", ws_ctx, {
        "stage": "b", **named(ws_ctx.workspace.relpath(stranger))})
    assert not refused.ok
    submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "b",
                                                    **named(cut.frames[0]["geometry"])})
    assert submitted.ok, submitted.summary
    run_input = Path(submitted.command[1])
    restart = next(ln for ln in parse_cpmd(run_input.read_text())["CPMD"]
                   if ln.strip().upper().startswith("RESTART"))
    assert has_keyword(parse_cpmd(run_input.read_text())["CPMD"], "RESTART")
    assert "GEOFILE" in restart.upper() and (run_input.parent / "GEOMETRY").is_file()
    assert _harness_lines_unedited(ws_ctx, run_input)


def _harness_lines_unedited(ctx, run_input: Path) -> bool:
    """What the harness rewrote in a run's own copy of its input (the &MIMIC PATHS of the run's
    directory, a RESTART line's GEOFILE, a continuation's steps) is no edit by hand."""
    from myrmidon.engines.file_origin import edit_findings

    return edit_findings(ctx, ctx.workspace.relpath(run_input)) == []


def test_a_classical_snapshot_starts_a_stage_of_the_same_system(ws_ctx):
    """A frame of a mock run reads as a real one does, and stands on the run it was cut from."""
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [MD, {**MD, "name": "next", "starts_from": "md"}])
    _ran(ws_ctx, "md")
    frames = REGISTRY.call("snapshot_select", ws_ctx, {"stage": "md", "n_frames": 1})
    assert frames.ok, frames.summary
    _ran(ws_ctx, "next", {"structure": frames.frames[0]["path"]})


def _study_before_selecting(ws_ctx, stages, **extra):
    """Acetone in water under an approved mandate that was written before any selection."""
    import shutil

    from tests.conftest import ACETONE, QM_HAMILTONIAN

    from myrmidon.core import mandate as mandates

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    for name in ("acetone_equilibrated.top", "acetone.itp", "acetone_equilibrated.gro"):
        (stage / name).write_text((ACETONE / name).read_text())
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    return {"question": "q", "ceiling_core_h": 5000.0, "hamiltonian": QM_HAMILTONIAN,
            "system_files": [{"path": "01_input/acetone_equilibrated.gro", "kind": "structure"},
                             {"path": "01_input/acetone_equilibrated.top", "kind": "topology"}],
            "selections": {"solute": {"of": "ligand"}}, "stages": stages, **extra}, mandates


def test_the_harness_partitions_a_region_from_what_its_stage_states(ws_ctx):
    """No selection before the mandate: the region's unstated charge is its atoms' topology
    charge, proposed with that source, never a silent default; preparing the first coupled
    stage partitions the region from its components, as a qm_region call of its own, and a
    stage restarting it reads that partition."""
    call, mandates = _study_before_selecting(ws_ctx, [
        _qmmm("first", qm_region={"components": ["solute"]}),
        _qmmm("second", qm_region={"components": ["ligand"]})])  # the manifest's group
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok and written.status == "ready", written.summary
    held = mandates.read_mandate(ws_ctx.workspace)
    assert held.method.stage("first").qm_region.charge == 0
    assert {"first.qm_region.charge", "second.qm_region.charge"} <= {
        lock for p in held.decisions.proposed for lock in p.locks}
    mandates.record_approval(ws_ctx.workspace, held, approver="researcher", via="terminal")
    for name in ("first", "second"):
        prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": name})
        assert prepared.ok, prepared.summary
        if name == "first":  # what the partition holds, for the agent to review
            assert (prepared.partition["qm_atoms"], prepared.partition["declared_charge"]) \
                == (10, 0)
    partitions = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "qm_region"]
    assert [p.params["selections"] for p in partitions] == [["add id >= 1 and id <= 10"]]


# (the stage's stated multiplicity, what preparing it says)
LEFT_OPEN = [(None, "QM_REGION_OPEN"), (2, None)]


@pytest.mark.parametrize("multiplicity,code", LEFT_OPEN)
def test_chemistry_a_later_selection_leaves_open_stops_the_stage_until_it_is_settled(
        ws_ctx, multiplicity, code):
    """Written before the selection the mandate could not ask; preparing the stage still does."""
    from tests.conftest import REGION

    region = {**REGION, **({"multiplicity": multiplicity} if multiplicity else {})}
    call, mandates = _study_before_selecting(ws_ctx, [_qmmm("first", qm_region=region)])
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok, written.summary
    mandates.record_approval(ws_ctx.workspace, mandates.read_mandate(ws_ctx.workspace),
                             approver="researcher", via="terminal")
    selected = _select_on(ws_ctx, "01_input/acetone_equilibrated.gro",
                          "add-bound resname is ACT")
    assert selected.derived_multiplicity is None
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert prepared.ok is (code is None), prepared.summary
    assert (prepared.error.code if prepared.error else None) == code


def test_a_lock_on_the_spin_does_not_settle_an_open_charge(ws_ctx):
    import json

    from tests.conftest import REGION

    call, _ = _study_before_selecting(ws_ctx, [_qmmm("first", qm_region={
        **REGION, "multiplicity": 1})])
    selected = _select_on(ws_ctx, "01_input/acetone_equilibrated.gro",
                          "add-bound resname is ACT")
    side = ws_ctx.workspace.resolve(next(a.path for a in selected.artifacts
                                         if a.role == "provenance"))
    side.write_text(json.dumps({**json.loads(side.read_text()), "charge": None}))
    spin = {"said": "a singlet", "locks": {"first.qm_region.multiplicity": 1}}
    asked = REGISTRY.call("mandate_write", ws_ctx, {**call, "decisions_yours": [spin]})
    assert asked.status != "ready"
    charge = {"said": "neutral", "locks": {"first.qm_region.charge": 0}}
    settled = REGISTRY.call("mandate_write", ws_ctx, {**call, "decisions_yours": [charge]})
    assert settled.status == "ready", settled.summary

