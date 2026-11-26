import re
from pathlib import Path

import pytest

from myrmidon.execution.backend import JobState
from myrmidon.execution.scripts import ScriptCollection, git_state, script_observation
from myrmidon.execution.tools_scripts import ScriptRunParams


def test_a_script_no_repository_holds_has_no_commit(tmp_path):
    script = tmp_path / "analysis" / "a.py"
    script.parent.mkdir()
    script.write_text("print(1)\n")
    assert git_state(None, script) == (None, None)


def test_a_script_that_left_a_declared_output_unwritten_is_told_to_set_its_outputs():
    obs = script_observation("script:sum", JobState.COMPLETED, 0, ScriptCollection(
        missing=["sum.txt"], looked_in=["the study root"]), "done")
    named = set(re.findall(r"\w+", obs.error.hint)) & set(ScriptRunParams.model_fields)
    assert (obs.error.code, "outputs" in named) == ("SCRIPT_OUTPUTS_MISSING", True)


REFUSED = ([], False, ["SCRIPT_EVIDENCE_NOT_OF_THIS_STUDY"] * 2)

# (the run and the sources a script cites; the measurements kept, by provenance, whether its
# figure's evidence is kept, the refusals): only the run and the unchanged files it was
# handed are its evidence
CITED = [
    ("md@ev-1", ["md/md.xtc"], (["script_declared"], True, [])),
    ("md@ev-9", ["md/md.xtc"], REFUSED),
    ("md@ev-1", ["md/changed.xtc"], REFUSED),
    ("md@ev-1", ["md/other.xtc"], REFUSED),
]


@pytest.mark.parametrize(("run", "sources", "kept"), CITED)
def test_script_declared_measurements_and_figure_sidecars_validate_sources(tmp_path, run,
                                                                           sources, kept):
    import json

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.execution.scripts import collect_outputs

    root, cwd = tmp_path / "study", tmp_path / "study" / "scripts"
    (root / "md").mkdir(parents=True)
    cwd.mkdir()
    for name in ("md.xtc", "changed.xtc", "other.xtc"):
        (root / "md" / name).write_text(name)
    handed = {f"md/{n}": sha256_file(root / "md" / n) for n in ("md.xtc", "changed.xtc")}
    (root / "md" / "changed.xtc").write_text("rewritten after it was handed")
    context = cwd / "_myrmidon_study.json"
    context.write_text(json.dumps({"stages": {"md": {"run_id": "md@ev-1"}}, "handed": handed}))
    (cwd / "_myrmidon_measurements.json").write_text(json.dumps([{
        "name": "rmsd", "statistics": {"mean": 1.2}, "unit": "Å", "stage": "md", "run": run,
        "reference": None, "transforms": ["superposition"], "sources": sources}]))
    (cwd / "rmsd.png").write_bytes(b"png")
    (cwd / "_myrmidon_figures.json").write_text(json.dumps([str(cwd / "rmsd.png")]))
    (cwd / "rmsd.png.myrmidon.json").write_text(json.dumps(
        {"evidence": {"measurements": ["rmsd"], "run": run, "sources": sources}}))
    out = collect_outputs(cwd, [], "o", "e", 0, root, study=True, context=context)
    assert ([m["context"]["provenance"] for m in out.measurements],
            "figure_evidence" in {a.role for a in out.artifacts},
            [f.id for f in out.findings]) == kept


def test_evidence_is_refused_where_the_script_rewrote_its_context(tmp_path):
    import json

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.execution.scripts import collect_outputs

    root, cwd = tmp_path / "study", tmp_path / "study" / "scripts"
    cwd.mkdir(parents=True)
    (root / "md.xtc").write_text("frames")
    context = cwd / "_myrmidon_study.json"
    context.write_text(json.dumps({"stages": {"md": {"run_id": "md@ev-1"}}, "handed": {}}))
    handed = sha256_file(context)
    context.write_text(json.dumps({"stages": {"md": {"run_id": "md@ev-1"}},
                                   "handed": {"md.xtc": sha256_file(root / "md.xtc")}}))
    (cwd / "_myrmidon_measurements.json").write_text(json.dumps([{
        "name": "rmsd", "statistics": {}, "run": "md@ev-1", "sources": ["md.xtc"]}]))
    out = collect_outputs(cwd, [], "o", "e", 0, root, study=True, context=context,
                          context_sha=handed)
    assert ([f.id for f in out.findings], out.measurements) == (
        ["SCRIPT_EVIDENCE_NOT_OF_THIS_STUDY"], [])


SCRIPTS = Path(__file__).parents[2] / "fixtures" / "scripts"
# (a failed script's stderr, the lines of it kept, the exception its failure states): the
# launcher's line after the exception, an exception alone, a traceback cut before its
# exception line (tests/fixtures/scripts/README.md)
EXCEPTIONS = [
    ("srun_attribute_error.err", None,
     "AttributeError: module 'MDAnalysis' has no attribute 'transform'"),
    ("runtime_error.err", None, "RuntimeError: the input it reads is not there yet"),
    ("runtime_error.err", -1, "Traceback (most recent call last):"),
]


@pytest.mark.parametrize("stderr, kept, raised", EXCEPTIONS)
def test_a_failed_script_states_its_exception_not_the_launchers_line(tmp_path, stderr, kept,
                                                                     raised):
    from myrmidon.execution.scripts import collect_outputs

    lines = (SCRIPTS / stderr).read_text().splitlines()[:kept]
    (tmp_path / "s.err").write_text("\n".join(lines) + "\n")
    (tmp_path / "s.out").write_text("")
    collected = collect_outputs(tmp_path, [], "s.out", "s.err", 1, tmp_path)
    failed = script_observation("script:s", JobState.FAILED, 1, collected, "")
    assert (failed.error.message, collected.log_tail.splitlines()[-1]) == (
        f"script:s failed (exit 1) — {raised}", lines[-1])
