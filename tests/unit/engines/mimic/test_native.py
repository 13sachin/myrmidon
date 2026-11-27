from pathlib import Path

import pytest

FIXTURES = Path(__file__).parents[3] / "fixtures"

@pytest.mark.parametrize("problem", [None, "missing", "changed", "role", "output", "sidecar",
                                     "transport", "shadow"])
def test_native_bundle_preconditions(ws_ctx, monkeypatch, problem):
    from myrmidon.core.mandate import NativeFile, NativeInput, Stage, pin_file
    from myrmidon.engines.mimic.native import native_bundle, prepare_native

    ws = ws_ctx.workspace
    content = (FIXTURES / "cpmd" / "native_state.inp").read_bytes()
    if problem == "transport":
        content = content.replace(b"PATHS", b"OTHER")
    inventory = []
    for name, role, data in [("input.inp", "cpmd_input", content),
                             ("run.tpr", "tpr", (FIXTURES / "cpmd" / "native_state.tpr")
                              .read_bytes()), ("aux/a.dat", "companion", b"first"),
                             ("aux/b.dat", "companion", b"second")]:
        pin = pin_file(ws, Path(name).name, data)
        inventory.append(NativeFile(source=name, destination=name, role=role, pin=pin))
    if problem in {"missing", "changed"}:
        path = ws.resolve(inventory[-1].pin.path)
        if problem == "missing":
            path.unlink()
        else:
            path.write_bytes(b"changed")
    if problem == "role":
        inventory[1].role = "companion"
    if problem in {"output", "sidecar"}:
        inventory[-1].destination = "cpmd.out" if problem == "output" else "input.inp.myrmidon.json"
    monkeypatch.delenv("CPMD_PP_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("PP_LIBRARY_PATH", raising=False)
    if problem == "shadow":
        from myrmidon.engines.mimic.cpmd_input import parse_cpmd
        from myrmidon.engines.mimic.system import qm_pseudopotentials

        name = next(iter(qm_pseudopotentials(parse_cpmd(content.decode()))))
        library = ws.root / "library"
        library.mkdir()
        (library / name).write_bytes(b"library")
        monkeypatch.setenv("CPMD_PP_LIBRARY_PATH", str(library))
        inventory[-1].destination = name
    stage = Stage(name="native", kind="native", regime="qmmm",
                  native=NativeInput(engine="cpmd", files=inventory))
    files, findings, coverage = native_bundle(ws_ctx, stage)
    assert bool(findings) is (problem is not None)
    assert coverage["science"] == "unverified"
    if problem is None:
        obs = prepare_native(ws_ctx, None, stage)
        assert obs.ok
        assert set(obs.files) == {"cpmd_input", "tpr", "native:aux/a.dat", "native:aux/b.dat"}
        for key, path in obs.files.items():
            assert ws.resolve(path).read_bytes() == files[key].read_bytes()
        assert len(obs.inputs) == 4


def _native_stage(ws_ctx, content):
    from myrmidon.core.mandate import NativeFile, NativeInput, Stage, pin_file

    ws_ctx.process.answer("gromacs", "dump", stdout=(
        FIXTURES / "gromacs" / "dump_s_solvated.out").read_text())
    files = []
    for destination, role, data in [("input/run.inp", "cpmd_input", content),
            ("run.tpr", "tpr", (FIXTURES / "cpmd" / "native_state.tpr").read_bytes()),
            ("a/value", "companion", b"first"), ("b/value", "companion", b"second")]:
        files.append(NativeFile(source=destination, destination=destination, role=role,
                               pin=pin_file(ws_ctx.workspace, Path(destination).name, data)))
    return Stage(name="native", kind="native", regime="qmmm",
                 native=NativeInput(engine="cpmd", files=files))
