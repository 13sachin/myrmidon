"""Dense real coupled output proves that a snapshot preserves one native physical state.

The second acetone is QM: native species order is not global atom order. Simultaneous MM
coordinates are the independent position witness; native velocities are authoritative.
"""

import hashlib
import json
import re
import shutil

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.lib.formats.libmdaxdr import TRRFile
from tests.integration.test_real_mimic import (
    CPMD_RANKS,
    ENGINES,
    FIXTURES,
    call,
    wait_job,
)
from tests.integration.test_real_mimic import (
    ctx as _ctx,
)

from myrmidon.core.lineage import stage_segments
from myrmidon.engines.facts import system_manifest
from myrmidon.engines.gromacs.common import run_gmx
from myrmidon.engines.mimic.cpmd_input import keyword_value, parse_cpmd

ctx = _ctx

pytestmark = [
    pytest.mark.mimic,
    pytest.mark.timeout(2400),
    pytest.mark.skipif(not all(ENGINES[e].available for e in ("gromacs", "cpmd", "mimicpy")),
                       reason="real CPMD + GROMACS + mimicpy not all available"),
]


def test_nonprefix_native_snapshots_and_reset_counter_continuation(
        ctx, approve_mandate):
    call(ctx, "study_create", name="native-snapshot", description="dense native state proof")
    ws = ctx.workspace
    inputs = ws.stage("inputs")
    for source in FIXTURES.iterdir():
        if source.is_dir():
            shutil.copytree(source, inputs / source.name)
        else:
            shutil.copy(source, inputs / source.name)
    files = {"structure": inputs / "two_acetones.gro", "topology": inputs / "two_acetones.top"}
    manifest = system_manifest(ctx, files)
    assert manifest.status == "resolved" and manifest.n_atoms == 26
    second = manifest.atom(11)[0]
    component, number = manifest.component(second)
    assert component.span_of(number) == (11, 20)
    assert {manifest.atom(i)[0] for i in range(11, 21)} == {second}
    approve_mandate(ctx, "Verify native state extraction on the second acetone", 64.,
        stages=[{"name": "dense", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE",
                 "steps": 20, "temperature_k": 300,
                 "qm_region": {"components": [second], "charge": 0, "multiplicity": 1,
                               "padding_nm": 0.4}}],
        hamiltonian={"mm": "amber", "qm": {"method": "blyp_mt", "cutoff_ry": 70},
                     "coupling": {"scheme": "mimic"}},
        **{role: ws.relpath(path) for role, path in files.items()})
    prepared = call(ctx, "stage_prepare", stage="dense", overrides={
        "&CPMD/TEMPERATURE": "300", "&CPMD/TRAJECTORY SAMPLE": "1", "&CPMD/STORE": "20",
        "nstxout": "1", "nstvout": "1", "nstenergy": "1"})
    sections = parse_cpmd(ws.resolve(prepared.files["cpmd_input"]).read_text(), unique=True)
    assert "MOLECULAR DYNAMICS BO" in [line.strip() for line in sections["CPMD"]]
    assert not any(line.strip().startswith("RESTART") for line in sections["CPMD"])
    assert float(keyword_value(sections, "&CPMD/TIMESTEP")) == 10.
    assert int(keyword_value(sections, "&CPMD/MAXSTEP")) == 20
    assert int(keyword_value(sections, "&CPMD/TRAJECTORY SAMPLE")) == 1
    assert float(keyword_value(sections, "&CPMD/TEMPERATURE")) == 300.
    assert set(_qm_order(sections)) == set(range(10, 20))
    assert not any("PARRINELLO" in line or "CELL" in line for line in sections["CPMD"])
    tpr = ws.resolve(prepared.files["tpr"])
    dump = run_gmx(ctx, ["dump", "-s", str(tpr)], tpr.parent)
    assert dump.returncode == 0, dump.stderr
    for key, expected in (("integrator", "mimic"), ("init-step", "0"),
                          ("nstxout", "1"), ("nstvout", "1"), ("nstenergy", "1")):
        assert re.search(rf"^\s*{key}\s*=\s*(\S+)", dump.stdout, re.M).group(1) == expected
    box_rows = re.findall(r"^\s*box\[\s*\d+\]=\{([^}]+)\}", dump.stdout, re.M)
    box = np.array([[float(v) for v in row.split(",")] for row in box_rows])
    assert box.shape == (3, 3) and np.allclose(box, np.diag(np.diag(box)))
    mimic = [line.strip() for line in sections["MIMIC"]]
    native_box = np.array(list(map(float, mimic[mimic.index("BOX") + 1].split())))
    assert np.allclose(np.diag(box), native_box * 0.0529177210859, atol=5e-6)
    # Dump decoding below is deliberately specific to this fixture: ACT twice, SOL twice.
    templates = re.split(r"^\s*moltype \(\d+\):\s*$", dump.stdout, flags=re.M)[1:]
    types = [list(map(int, re.findall(r"atom\[\s*\d+\]=\{type=\s*(\d+),", t)))
             for t in templates]
    assert list(map(len, types)) == [10, 3]
    numeric_types = types[0] * 2 + types[1] * 2
    (ws.root / "native-types.dump").write_text(dump.stdout)
    evidence = []
    for continuation in (False, True):
        options = {"continue_run": True, "extend_ps": 0.00483776865301} if continuation else {}
        job = call(ctx, "stage_run", stage="dense", cores=CPMD_RANKS + 1,
                   walltime_min=15, **options)
        done = wait_job(ctx, job.job_id, timeout=1200)
        assert done.state == "COMPLETED", f"{done.summary}\n{done.log_tail or ''}"
        evidence.append(_check_segment(ctx, numeric_types, continuation))
        (ws.root / "native-state-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


def _check_segment(ctx, numeric_types, continuation):
    ws = ctx.workspace
    submission, outputs, _ = stage_segments(ws, "dense")[-1]
    actual_input = ws.resolve(next(a.path for a in submission.outputs if a.role == "cpmd_input"))
    sections = parse_cpmd(actual_input.read_text(), unique=True)
    restart = [line for line in sections["CPMD"] if line.strip().startswith("RESTART")]
    assert bool(restart) == continuation
    assert not ({"ALL", "ACCUMULATORS"} & set(" ".join(restart).split()))
    qm = _qm_order(sections)
    order = qm + sorted(set(range(26)) - set(qm), key=lambda i: (numeric_types[i], i))
    assert sorted(order) == list(range(26))
    paths = {a.role: ws.resolve(a.path) for a in outputs}
    native = np.loadtxt(paths["qm_trajectory"])
    steps = list(dict.fromkeys(native[:, 0].astype(int)))
    assert {5, 11} <= set(steps)
    mm = {}
    trr = next(ws.resolve(a.path) for a in outputs if a.path.endswith(".trr"))
    with TRRFile(str(trr), "r") as reader:
        while True:
            try:
                frame = reader.read()
            except EOFError:
                break
            mm[frame.step] = (frame.x.copy(), frame.box.copy())
    evidence = {"segment": submission.event_id, "continuation": continuation, "frames": []}
    preserved = []
    for step, selector in ((5, {"frames": [steps.index(5)]}),
                           (11, {"time_ps": 11 * 10 * 2.418884326505e-5})):
        picked = call(ctx, "snapshot_select", stage="dense", segment=submission.event_id,
                      **selector)
        chosen, = picked.frames
        assert chosen["step"] == step
        assert chosen["time_ps"] == pytest.approx(step * 10 * 2.418884326505e-5, abs=1e-12)
        assert chosen["time_origin"] == "segment_local_reset_counter"
        gro_path, geometry_path = ws.resolve(chosen["structure"]), ws.resolve(chosen["geometry"])
        gro = mda.Universe(str(gro_path))
        same, box = mm[step]
        before, _ = mm[step - 1]
        lengths = np.diag(box)
        assert np.allclose(box, np.diag(lengths))
        positions = gro.atoms.positions * 0.1
        residual = positions - same
        residual -= np.rint(residual / lengths) * lengths
        assert np.max(np.abs(residual)) <= 0.000512
        assert np.allclose(gro.dimensions[:3] * 0.1, lengths, atol=5.1e-6)
        previous = positions - before
        previous -= np.rint(previous / lengths) * lengths
        assert np.max(np.abs(previous)) > 0.000512, "adjacent frames do not resolve the control"
        rows = native[native[:, 0] == step, 1:]
        assert rows.shape == (26, 6) and np.isfinite(rows).all()
        expected_velocity = np.empty((26, 3))
        expected_velocity[order] = rows[:, 3:] * (0.0529177210859 / 2.418884326505e-5)
        error_velocity = np.max(np.abs(gro.atoms.velocities * 0.1 - expected_velocity))
        assert error_velocity <= 0.000051
        assert np.allclose(np.loadtxt(geometry_path), rows, rtol=0, atol=5.1e-13)
        preserved.extend((path, hashlib.sha256(path.read_bytes()).hexdigest())
                         for path in (gro_path, geometry_path))
        evidence["frames"].append({"native_step": step, "same_mm_step": step,
            "previous_mm_step": step - 1, "max_position_error_nm": float(abs(residual).max()),
            "previous_frame_error_nm": float(abs(previous).max()),
            "max_velocity_error_nm_ps": float(error_velocity), "selection": chosen,
            "mm_trajectory": ws.relpath(trr)})
    assert len({str(path) for path, _ in preserved}) == 4
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest
               for path, digest in preserved)
    return evidence


def _qm_order(sections):
    """This fixture has ten QM atoms; explicit targets identify their native prefix."""
    lines = [line.strip() for line in sections["MIMIC"]]
    start = lines.index("OVERLAPS")
    count = int(lines[start + 1])
    overlaps = [list(map(int, line.split())) for line in lines[start + 2:start + 2 + count]]
    assert count == 10 and {row[1] for row in overlaps} == set(range(11, 21))
    assert {row[3] for row in overlaps} == set(range(1, 11))
    return [row[1] - 1 for row in sorted(overlaps, key=lambda row: row[3])]
