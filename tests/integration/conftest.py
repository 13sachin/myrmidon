"""Require explicit opt-in for real engines and the localhost MPI toy."""

import os
from pathlib import Path

import pytest

AUTHORISED = os.getenv("MYRMIDON_REAL_ENGINES") == "1"
LOCAL_MPI = os.getenv("MYRMIDON_TEST_LOCAL_MPI") == "1"
LIVE_SLURM = os.getenv("MYRMIDON_TEST_LIVE_SLURM") == "1"

if AUTHORISED:
    # the test modules look for the engines on import: without the machine's env script a
    # real-engine run would skip every test instead of running it
    from myrmidon.config import MyrmidonConfig
    from myrmidon.execution.envscript import apply_env_script

    apply_env_script(MyrmidonConfig.load().env_script)


def pytest_collection_modifyitems(config, items):
    here = Path(__file__).parent
    toy = here / "test_psij_mpi.py"
    selection = config.getoption("markexpr").strip()
    for item in items:
        if not item.path.is_relative_to(here):
            continue
        if (item.path == toy and item.get_closest_marker("psij_local_mpi")
                and not item.get_closest_marker("slurm")):
            if selection != "psij_local_mpi" or not LOCAL_MPI:
                item.add_marker(pytest.mark.skip(
                    reason="select -m psij_local_mpi and set MYRMIDON_TEST_LOCAL_MPI=1"
                ))
        elif not AUTHORISED:
            item.add_marker(pytest.mark.skip(
                reason="real-engine test: set MYRMIDON_REAL_ENGINES=1 to authorise it"
            ))
        elif (item.path == toy and item.get_closest_marker("slurm")
              and (selection != "slurm" or not LIVE_SLURM)):
            item.add_marker(pytest.mark.skip(
                reason="select -m slurm and set MYRMIDON_TEST_LIVE_SLURM=1 for the MPI toy"
            ))


def pytest_runtest_setup(item):
    """A test marked for a renderer is skipped, with discovery's own reason, on a machine
    that does not have it."""
    marked = [name for name in ("vmd", "chimerax") if item.get_closest_marker(name)]
    if not (AUTHORISED and marked):
        return
    from myrmidon.config import MyrmidonConfig
    from myrmidon.engines import discovery

    config = MyrmidonConfig.load()
    found = {"vmd": lambda: discovery.find_vmd(config, discovery.find_povray(config)),
             "chimerax": lambda: discovery.find_chimerax(config)}
    for name in marked:
        info = found[name]()
        if not info.available:
            pytest.skip(f"real {name} not runnable here: {info.hint}")


@pytest.fixture
def approve_mandate():
    """Write a mandate over the built system and record the researcher's yes, so the jobs
    run under the gate the way a study's jobs do."""

    def approve(ctx, question, ceiling_core_h, stages=(), hamiltonian=None, selections=None,
                deliverables=(), **files):
        from myrmidon.core import mandate as mandates
        from myrmidon.core.tool import REGISTRY

        system = [{"path": path, "kind": kind} for kind, path in files.items()]
        observables = {d["name"]: {k: v for k, v in d.items() if k != "name"}
                       for d in deliverables}
        protocol = REGISTRY.call("protocol_write", ctx, {
            "system_files": system, "stages": list(stages),
            **({"hamiltonian": hamiltonian} if hamiltonian else {}),
            **({"selections": selections} if selections else {}),
            **({"observables": observables} if observables else {})})
        assert protocol.ok, protocol.summary
        written = REGISTRY.call("mandate_write", ctx, {
            "question": question, "ceiling_core_h": ceiling_core_h})
        assert written.ok, written.summary
        ws = ctx.workspace
        held = mandates.read_mandate(ws)
        mandates.record_approval(ws, held, approver="researcher", via="terminal")
        return held

    return approve
