import pytest

from myrmidon.core.tool import ToolContext
from myrmidon.engines import process


def test_a_quick_call_runs_the_binary_and_answers_with_what_it_printed(tmp_path):
    done = process.run(None, "shell", ["sh", "-c", "echo out; echo err >&2; exit 3"], tmp_path)
    assert (done.returncode, done.stdout, done.stderr) == (3, "out\n", "err\n")


def test_a_context_that_answers_calls_answers_in_place_of_the_binary(tmp_path, engine):
    engine.answer("gromacs", "dump", stdout="nsteps = 1\n")
    done = process.run(ToolContext(process=engine), "gromacs", ["gmx", "dump", "-s", "x.tpr"],
                       tmp_path)
    assert (done.stdout, engine.calls) == ("nsteps = 1\n",
                                           [("gromacs", ["gmx", "dump", "-s", "x.tpr"], None)])


def test_output_that_is_not_utf8_is_read_with_stand_ins_not_refused(tmp_path):
    done = process.run(None, "shell", ["sh", "-c", r"printf '\377\376ok'"], tmp_path)
    assert done.stdout == "��ok"


def test_a_call_cut_off_at_its_timeout_leaves_nothing_it_started_running(tmp_path):
    """A child that started a child of its own: both end with the call."""
    import os
    import time
    from types import SimpleNamespace as NS


    pid_file = tmp_path / "grandchild.pid"
    with pytest.raises(process.TimeoutExpired):
        process.run(NS(process=None), "script",
                    ["sh", "-c", f"sleep 60 & echo $! > {pid_file}; wait"], tmp_path,
                    timeout=1)
    grandchild = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    alive = True
    while alive and time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
            with open(f"/proc/{grandchild}/stat") as stat:
                alive = stat.read().split()[2] != "Z"
        except (ProcessLookupError, FileNotFoundError):
            alive = False
        time.sleep(0.1)
    assert not alive
