from pathlib import Path

import pytest

FIXTURES = Path(__file__).parents[3] / "fixtures"

@pytest.mark.parametrize("problem", [None, "missing", "changed", "role", "output", "sidecar",
                                     "transport", "shadow"])
def test_native_bundle_preconditions(ws_ctx, monkeypatch, problem):
    from myrmidon.core.mandate import NativeFile, NativeInput, Stage, pin_file
    from myrmidon.engines.mimic.native import native_bundle, prepare_native
    from myrmidon.engines.registry import NativePreparation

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
        obs = prepare_native(ws_ctx, NativePreparation(None, stage))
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


SUPPLIED = (FIXTURES / "cpmd" / "native_state.inp").read_bytes()
VDW_SECTION = (b"&VDW\n EMPIRICAL CORRECTION\n  VDW PARAMETERS\n  ALL DFT-D2\n"
               b" END EMPIRICAL CORRECTION\n&END\n")


# (the caller's overrides; the prepared CPMD input). Every byte the keys do not set is the
# supplied one: other sections, comments, indentation, the &MIMIC CUTOFF DISTANCE beside
# &SYSTEM's CUTOFF; removing what the input does not state changes nothing.
@pytest.mark.parametrize("overrides, prepared", [
    ({}, SUPPLIED),
    ({"&SYSTEM/CUTOFF": "90."}, SUPPLIED.replace(b" CUTOFF\n  70\n", b" CUTOFF\n  90.\n")),
    ({"&CPMD/MAXSTEP": None}, SUPPLIED.replace(b" MAXSTEP\n  20\n", b"")),
    ({"&CPMD/LSD": True}, SUPPLIED.replace(b"  1\n&END\n\n&SYSTEM", b"  1\n LSD\n&END\n\n&SYSTEM")),
    ({"&VDW/EMPIRICAL CORRECTION": "VDW PARAMETERS\nALL DFT-D2"}, SUPPLIED + VDW_SECTION),
    ({"&CPMD/LSD": None, "&VDW/EMPIRICAL CORRECTION": False}, SUPPLIED),
], ids=["none", "cutoff", "removed", "added_keyword", "added_section", "absent_removed"])
def test_a_supplied_input_takes_overrides_as_recorded_splices(ws_ctx, monkeypatch, overrides,
                                                               prepared):
    from myrmidon.core.artifacts import derived_from
    from myrmidon.engines.mimic.native import prepare_native
    from myrmidon.engines.registry import NativePreparation

    monkeypatch.delenv("CPMD_PP_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("PP_LIBRARY_PATH", raising=False)
    stage = _native_stage(ws_ctx, SUPPLIED)
    obs = prepare_native(ws_ctx, NativePreparation(None, stage, overrides))
    ws = ws_ctx.workspace
    written = ws.resolve(obs.files["cpmd_input"])
    pin = stage.native.files[0].pin
    assert (written.read_bytes(), derived_from(written, ws.resolve(pin.path), pin.sha256)) == (
        prepared, True)


# keys with no single place in the supplied input
@pytest.mark.parametrize("overrides", [
    {"&MIMIC/PATHS": "/elsewhere"},
    {"&CPMD/NOSE IONS": "300. 3000.", "&CPMD/NOSE IONS MASSIVE": "300. 3000."},
    {"anything": 1},
], ids=["execution_owned", "one_keyword_twice", "no_cpmd_key"])
def test_a_key_with_no_single_place_in_a_supplied_input_stops(ws_ctx, overrides):
    from myrmidon.engines.mimic.native import prepare_native
    from myrmidon.engines.registry import NativePreparation

    obs = prepare_native(ws_ctx, NativePreparation(None, _native_stage(ws_ctx, SUPPLIED),
                                                   overrides))
    assert obs.error.code == "NATIVE_OVERRIDE_UNPLACED"


def test_a_spliced_input_is_staged_with_its_paths_and_holds_only_as_recorded(ws_ctx,
                                                                             monkeypatch):
    from myrmidon.core.artifacts import derived_from, sha256_file
    from myrmidon.engines.mimic.launch import align_mimic_paths
    from myrmidon.engines.mimic.native import prepare_native
    from myrmidon.engines.registry import NativePreparation

    monkeypatch.delenv("CPMD_PP_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("PP_LIBRARY_PATH", raising=False)
    ws = ws_ctx.workspace
    stage = _native_stage(ws_ctx, SUPPLIED)
    prepared = ws.resolve(prepare_native(ws_ctx, NativePreparation(None, stage, {
        "&SYSTEM/CUTOFF": "90."})).files["cpmd_input"])
    run_dir = ws.stage("native") / "run"
    run_dir.mkdir()
    staged, _ = align_mimic_paths(prepared, run_dir, native=True,
                                  expected_sha256=sha256_file(prepared))
    pin = stage.native.files[0].pin
    pinned = ws.resolve(pin.path)
    held = derived_from(prepared, pinned, pin.sha256)
    prepared.chmod(0o644)
    prepared.write_bytes(prepared.read_bytes().replace(b"  90.\n", b"  95.\n"))
    assert (staged.read_bytes(), held, derived_from(prepared, pinned, pin.sha256)) == (
        SUPPLIED.replace(b"  70\n", b"  90.\n").replace(
            b"PATHS\n        1\n.\n", f"PATHS\n        1\n{run_dir.resolve()}\n".encode()),
        True, False)
