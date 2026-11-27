import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.unit.engines.mimic.test_pp_runtime import prepared as prepared

from myrmidon.core.observation import model_view
from myrmidon.engines.mimic.batch import PREPARED_FILENAME, collect_scan


def test_scan_collection_reports_unread_preparation_metadata(ws_ctx):
    from myrmidon.engines.mimic.batch import _prepared_frames

    run = ws_ctx.workspace.stage("run")
    path = run / PREPARED_FILENAME
    path.write_text('{"frames": [{"index": 0, "prepared": true}, {"index": "bad"}]}')
    reading = _prepared_frames(path)
    assert reading.value == {0: True}
    assert reading.unread[0].section == "prepared frames"
    record = SimpleNamespace(spec=SimpleNamespace(cwd=str(run)), meta={"frames": [0, 1]})
    obs = collect_scan(ws_ctx, record, None, None)
    assert obs.frames[0]["prepared"] is True
    assert obs.frames[1]["prepared"] is None
    unread = [f for f in model_view(obs)["findings"] if f["id"] == "READER_DATA_UNREAD"]
    assert unread[0]["details"]["file"] == ws_ctx.workspace.relpath(path)
    assert unread[0]["details"]["count"] == 1
    saved = json.loads((run / "frames.json").read_text())
    assert saved["findings"][0]["details"] == unread[0]["details"]


def test_preparation_reader_distinguishes_empty_missing_and_invalid(tmp_path):
    from myrmidon.engines.mimic.batch import _prepared_frames

    path = tmp_path / PREPARED_FILENAME
    assert _prepared_frames(path).unread
    for text in ("{", "[]", '{"frames": {}}'):
        path.write_text(text)
        assert _prepared_frames(path).unread
    path.write_text('{"frames": []}')
    reading = _prepared_frames(path)
    assert reading.value == {} and not reading.unread


def test_completed_frames_keep_valid_rows_and_saved_findings(ws_ctx, monkeypatch):
    from myrmidon.core import lineage
    from myrmidon.engines.mimic.batch import frames_done, frames_to_run
    from myrmidon.engines.reading import Unread

    path = ws_ctx.workspace.root / "frames.json"
    finding = Unread("prepared frames", 1, "bad row", "invalid row").finding("prepared.json")
    path.write_text(json.dumps({"frames": [{"index": 0, "ok": True}, {"index": "bad"}],
                                "findings": [finding.model_dump(mode="json")]}))
    monkeypatch.setattr(lineage, "stage_runs", lambda *args: [
        ([SimpleNamespace(path="frames.json")], None)])
    stage = SimpleNamespace(name="reference", scan=SimpleNamespace(values=[0, 1]))
    done, findings = frames_done(ws_ctx, stage)
    assert done == {0}
    assert {f.details["section"] for f in findings} == {"completed frames", "prepared frames"}
    chosen, findings = frames_to_run(ws_ctx, stage, [])
    assert chosen == [1] and len(findings) == 2
    path.write_text("{")
    done, findings = frames_done(ws_ctx, stage)
    assert done == set() and findings[0].details["first_row"] == "{"
    assert frames_to_run(ws_ctx, stage, [1]) == ([1], [])


def test_completed_frame_reader_distinguishes_empty_and_unread(tmp_path):
    from myrmidon.engines.mimic.batch import _completed_frames

    path = tmp_path / "frames.json"
    assert _completed_frames(path).unread
    for text in ('[]', '{"frames": {}}', '{"frames": [], "findings": [null]}'):
        path.write_text(text)
        assert _completed_frames(path).unread
    path.write_text('{"frames": []}')
    reading = _completed_frames(path)
    assert reading.value == (set(), []) and not reading.unread


def test_unread_trajectory_count_retains_the_input_pair(tmp_path):
    from myrmidon.engines.mimic.batch import frames_in

    structure, trajectory = tmp_path / "missing.gro", tmp_path / "missing.trr"
    reading = frames_in(structure, trajectory)
    assert reading.value is None
    assert reading.unread[0].section == "trajectory frames"
    assert str(structure) in reading.unread[0].first_row
    assert str(trajectory) in reading.unread[0].first_row


@pytest.fixture
def scan_preparation(ws_ctx, prepared, monkeypatch):
    from unittest.mock import MagicMock

    import MDAnalysis as mda

    from myrmidon.engines.mimic import batch, qm_region
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd, render_cpmd
    from myrmidon.engines.mimic.pp_runtime import prepared_potentials, species_assignment

    inp, library, record = prepared
    original = inp.read_text()
    counts = prepared_potentials(ws_ctx, parse_cpmd(original), inp.parent).value
    assignment = species_assignment(parse_cpmd(original), counts, 10).value
    empty = parse_cpmd(original)
    empty["ATOMS"] = []
    run = ws_ctx.workspace.run_dir(inp.parent, "frames")
    (run / "f00000").mkdir()
    for name in (batch.RUN_INPUT, batch.RUN_TPR, "cpmd.inp", "index.ndx"):
        (run / "f00000" / name).write_text("stale launch input")
    monkeypatch.setattr(mda, "Universe", lambda *args: SimpleNamespace(
        trajectory=[None, None], atoms=[None]))
    monkeypatch.setattr(mda, "Writer", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(qm_region, "prepqm_argv", lambda *args: ["prepqm"])
    state = SimpleNamespace(outputs={"f00000": original, "f00001": original},
                            indexes={"f00000": tuple(range(1, 11)),
                                     "f00001": tuple(range(1, 11))}, grompp_ok=True, calls=[])

    def execute(argv, cwd, log, stdin=None):
        state.calls.append(argv[0])
        if argv[0] == "prepqm":
            output = state.outputs.get(cwd.name)
            if output is not None:
                (cwd / "cpmd.inp").write_text(output)
            atoms = state.indexes.get(cwd.name)
            if atoms is not None:
                (cwd / "index.ndx").write_text("[ QM ]\n" + " ".join(map(str, atoms)))
            return True
        Path(argv[argv.index("-o") + 1]).touch()
        return state.grompp_ok

    monkeypatch.setattr(batch, "_run", execute)
    params = {"run_dir": str(run), "view": {"source": str(inp), "topology": str(inp),
              "record": str(inp), "changed": []}, "method_input": str(inp),
              "selections": ["select"], "quit_cmd": "q", "structure": "structure.gro",
              "trajectory": "frames.trr", "frames": [0], "mimicpy": "prepqm",
              "qm_group": "QM", "padding_nm": 0.3, "charge": 0, "multiplicity": 1,
              "gmx": "gmx", "mdp": "run.mdp", **record,
              "atom_pseudopotentials": assignment, "mm_atoms": 10}
    variants = {"unchanged": original, "pp_table": original.replace("C_MT_BLYP", "C_OTHER"),
                "selection": render_cpmd(empty), "no_output": None}
    return SimpleNamespace(run=run, params=params, state=state, variants=variants,
                           library=library, record=record)


def _assert_rejected(scan):
    from myrmidon.engines.mimic import batch

    assert not (scan.run / "f00000" / batch.RUN_INPUT).exists()
    assert not (scan.run / "f00000" / batch.RUN_TPR).exists()
    saved = json.loads((scan.run / batch.PREPARED_FILENAME).read_text())
    assert not saved["frames"][0]["prepared"]


def test_scan_publishes_matching_generated_species(scan_preparation):
    from myrmidon.engines.mimic import batch

    scan = scan_preparation
    assert batch.prepare(scan.params)[0]["prepared"]
    assert (scan.run / "f00000" / batch.RUN_INPUT).exists()
    assert (scan.run / "f00000" / batch.RUN_TPR).exists()
    assert scan.state.calls == ["prepqm", "gmx"]


@pytest.mark.parametrize("output", ["pp_table", "selection"])
def test_scan_rejects_changed_generated_species(scan_preparation, output):
    from myrmidon.engines.mimic import batch

    scan = scan_preparation
    scan.state.outputs["f00000"] = scan.variants[output]
    assert not batch.prepare(scan.params)[0]["prepared"]
    _assert_rejected(scan)
    assert scan.state.calls == ["prepqm"]
    assert "PP_DEPENDENCY_REPREPARE" in (scan.run / batch.LOG_FILENAME).read_text()


def test_scan_rechecks_library_file_bytes(scan_preparation):
    from myrmidon.engines.mimic import batch

    scan = scan_preparation
    name = scan.record["pseudopotentials"][0]["name"]
    with (scan.library / name).open("ab") as stream:
        stream.write(b"\n")
    assert not batch.prepare(scan.params)[0]["prepared"]
    _assert_rejected(scan)
    assert scan.state.calls == ["prepqm"]
    assert "PP_DEPENDENCY_REPREPARE" in (scan.run / batch.LOG_FILENAME).read_text()


@pytest.mark.parametrize("output", ["selection", "no_output"])
def test_scan_failed_rerun_cannot_launch_stale_point_while_another_succeeds(
        scan_preparation, output):
    from myrmidon.engines.mimic import batch

    scan = scan_preparation
    scan.state.outputs["f00000"] = scan.variants[output]
    scan.params["frames"] = [0, 1]
    result = batch.prepare(scan.params)
    assert [row["prepared"] for row in result] == [False, True]
    _assert_rejected(scan)
    assert (scan.run / "f00001" / batch.RUN_INPUT).exists()
    assert (scan.run / "f00001" / batch.RUN_TPR).exists()
    assert scan.state.calls == ["prepqm", "prepqm", "gmx"]


def test_scan_removes_partial_launch_pair_when_grompp_fails(scan_preparation):
    from myrmidon.engines.mimic import batch

    scan = scan_preparation
    scan.state.grompp_ok = False
    assert not batch.prepare(scan.params)[0]["prepared"]
    _assert_rejected(scan)
    assert scan.state.calls == ["prepqm", "gmx"]


@pytest.mark.parametrize("index_atoms", [None, (1, 2, 3)])
def test_scan_requires_fresh_matching_index_before_partner_compilation(
        scan_preparation, index_atoms):
    from myrmidon.engines.mimic import batch

    scan = scan_preparation
    scan.state.indexes["f00000"] = index_atoms
    scan.params["frames"] = [0, 1]
    assert [row["prepared"] for row in batch.prepare(scan.params)] == [False, True]
    _assert_rejected(scan)
    assert scan.state.calls == ["prepqm", "prepqm", "gmx"]
    assert "PP_DEPENDENCY_REPREPARE" in (scan.run / batch.LOG_FILENAME).read_text()


def test_scan_rejects_equal_count_ordinary_and_capped_carbon_assignment_swap(
        scan_preparation):
    from myrmidon.engines.mimic import batch
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.partition_record import pp_facts
    from myrmidon.engines.mimic.pp_library import pseudopotential_species
    from myrmidon.engines.mimic.pp_runtime import dependencies_match, species_assignment

    scan = scan_preparation
    template = ("&MIMIC\nPATHS\n1\n/run\nOVERLAPS\n2\n2 1 1 1\n2 2 1 2\n&END\n"
                "&ATOMS\n*C_MT_BLYP\nLMAX=P\n1\n0 0 0\n"
                "*C_CAP_BLYP_KOMIN\nLMAX=P\n1\n1 0 0\n&END\n")
    original = pseudopotential_species(parse_cpmd(template), library=scan.library)
    swapped = template.replace("2 1 1 1\n2 2 1 2", "2 2 1 1\n2 1 1 2")
    actual = pseudopotential_species(parse_cpmd(swapped), library=scan.library)
    scan.params.update(pp_facts(original.value, 0))
    scan.params["atom_pseudopotentials"] = species_assignment(
        parse_cpmd(template), original.value, 10).value
    scan.state.outputs["f00000"] = swapped
    scan.state.indexes["f00000"] = (1, 2)
    assert dependencies_match(original.value["species"], str(scan.library), actual)
    assert not batch.prepare(scan.params)[0]["prepared"]
    _assert_rejected(scan)
    assert scan.state.calls == ["prepqm"]
    assert "observed_assignment" in (scan.run / batch.LOG_FILENAME).read_text()
