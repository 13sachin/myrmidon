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
