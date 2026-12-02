"""A coupled compiled seed: the researcher's complete CPMD input and tpr, transported as
approved."""

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parents[3] / "fixtures"
SUPPLIED = (FIXTURES / "cpmd" / "native_state.inp").read_bytes()
TPR = (FIXTURES / "cpmd" / "native_state.tpr").read_bytes()


def supplied_stage(ws_ctx, content=SUPPLIED, files=None):
    """A task stage seeded with a complete CPMD input, its tpr and two companions, each
    pinned; ``files`` in their place when given."""
    from myrmidon.core.simulation import Stage, SuppliedFile, pin_file

    ws_ctx.process.answer("gromacs", "dump", stdout=(
        FIXTURES / "gromacs" / "dump_s_solvated.out").read_text())
    rows = files or [("input/run.inp", "cpmd_input", content), ("run.tpr", "tpr", TPR),
                     ("a/value", "companion", b"first"), ("b/value", "companion", b"second")]
    seed = [SuppliedFile(source=dest, destination=dest, role=role,
                         pin=pin_file(ws_ctx.workspace, Path(dest).name, data))
            for dest, role, data in rows]
    return Stage(name="supplied", kind="task", regime="qmmm", seed={"files": seed})


# (what is wrong with the bundle; the role its QM input is supplied under, the engine-neutral
# one read as CPMD's own)
@pytest.mark.parametrize("problem, role", [
    (None, "cpmd_input"), (None, "qm_input"), *((p, "cpmd_input") for p in (
        "missing", "changed", "output", "sidecar", "transport", "shadow"))])
def test_a_supplied_bundle_is_transported_only_as_approved(ws_ctx, monkeypatch, problem, role):
    from myrmidon.engines.mimic.supplied import seed_findings, supplied_files

    ws = ws_ctx.workspace
    content = SUPPLIED.replace(b"PATHS", b"OTHER") if problem == "transport" else SUPPLIED
    last = ("aux/b.dat", "companion", b"second")
    if problem in {"output", "sidecar"}:
        last = ("cpmd.out" if problem == "output" else "input.inp.myrmidon.json", *last[1:])
    monkeypatch.delenv("CPMD_PP_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("PP_LIBRARY_PATH", raising=False)
    if problem == "shadow":  # a library pseudopotential of the name a companion supplies
        from myrmidon.engines.mimic.cpmd_input import parse_cpmd
        from myrmidon.engines.mimic.system import qm_pseudopotentials

        name = next(iter(qm_pseudopotentials(parse_cpmd(content.decode()))))
        library = ws.root / "library"
        library.mkdir()
        (library / name).write_bytes(b"library")
        monkeypatch.setenv("CPMD_PP_LIBRARY_PATH", str(library))
        last = (name, *last[1:])
    stage = supplied_stage(ws_ctx, files=[("input.inp", role, content),
                                          ("run.tpr", "tpr", TPR),
                                          ("aux/a.dat", "companion", b"first"), last])
    if problem in {"missing", "changed"}:
        path = ws.resolve(stage.seed.files[-1].pin.path)
        path.unlink() if problem == "missing" else path.write_bytes(b"changed")
    files, findings, coverage = supplied_files(ws_ctx, stage)
    assert (bool(findings), coverage["science"]) == (problem is not None, "unverified")
    assert problem is not None or set(files) == {"cpmd_input", "tpr", "companion:aux/a.dat",
                                                 "companion:aux/b.dat"}
    # what its preparation says: what stops the transport, and the science left unverified
    said = seed_findings(ws_ctx, stage)
    assert ([f.id for f in said[:-1]], said[-1].id, said[-1].details) == (
        [f.id for f in findings], "SEED_SCIENCE_UNVERIFIED", coverage)
