"""What the user changed in an engine file, and what that means.

The file is the interface. A researcher opens
`heat.mdp` in any editor and changes a number; nothing in the file is myrmidon's, so
the harness notices by diffing the file against the sidecar `inputset_apply` left.
A value on the experiment the study declared becomes theirs; any other value the
inputset states is a
finding to acknowledge; a key the input set never mentions is an addition.
"""

import re

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.file_origin import (
    file_origin,
)

HEAT = {"inputset": "gromacs.npt", "method": "forcefield.amber",
        "output": "01_input/heat.mdp", "overrides": {"gen_seed": 20260913, "nsteps": 100000}}


@pytest.fixture
def rendered(ws_ctx, solvated):
    obs = REGISTRY.call("inputset_apply", ws_ctx, {**HEAT, **solvated})
    assert obs.ok, obs.summary
    return ws_ctx


def _edit(ws, pattern, replacement, path="01_input/heat.mdp"):
    path = ws.root / path
    path.write_text(re.sub(pattern, replacement, path.read_text(), flags=re.M))


def test_a_rendered_file_is_all_the_protocols(rendered):
    origin = file_origin(rendered, "01_input/heat.mdp")
    assert origin.provenance == "inputset"
    assert origin.inputset == "gromacs.npt"
    assert {k.status for k in origin.keys} == {"unchanged"}
    assert not origin.edited and origin.findings == []
    # except the one value the caller set, which the sidecar already knew was theirs
    seed = next(k for k in origin.keys if k.key == "gen_seed")
    assert seed.origin == "user" and seed.value == "20260913"
    assert len([k for k in origin.keys if k.origin.startswith("inputset:")]) > 20


def _append(ws, text):
    path = ws.root / "01_input" / "heat.mdp"
    path.write_text(path.read_text() + text)


# (the hand edit; key -> status it now has; finding -> severity). A stated value is a
# finding the report carries; an added key is an addition and a dropped one a decision;
# GROMACS spelling ('-' for '_', case) is not an edit at all.
EDITS = [
    ([(r"^integrator\s*=.*$", "integrator = steep")],
     {"integrator": "changed"}, {"INPUTSET_VALUE_FIXED": "info"}),
    ([(r"^tcoupl\s*=.*$", ""), "\nfreezegrps = Protein\n"],
     {"tcoupl": "removed", "freezegrps": "added"},
     {"INPUTSET_VALUE_ADDED": "info", "INPUTSET_VALUE_REMOVED": "info"}),
    ([(r"^DispCorr\s*=\s*EnerPres.*$", "dispcorr = EnerPres"),
      (r"^cutoff-scheme\s*=\s*Verlet.*$", "cutoff_scheme = Verlet")],
     {}, {}),
]


@pytest.mark.parametrize("edits,statuses,findings", EDITS)
def test_a_hand_edit_is_classified_by_whose_value_it_was(rendered, edits, statuses,
                                                         findings):
    for edit in edits:
        if isinstance(edit, str):
            _append(rendered.workspace, edit)
        else:
            _edit(rendered.workspace, *edit)
    origin = file_origin(rendered, "01_input/heat.mdp")
    assert {k.key: k.status for k in origin.keys if k.status != "unchanged"} == statuses
    assert {f.id: f.severity for f in origin.findings} == findings
    assert origin.edited is bool(statuses)


def test_a_cpmd_input_round_trips_too(ws_ctx):
    obs = REGISTRY.call("inputset_apply", ws_ctx, {
        "inputset": "cpmd.fm_singlepoint", "method": "qm.blyp_mt",
        "output": "01_input/sp.inp", "overrides": {"&SYSTEM/CHARGE": "0.0"}})
    assert obs.ok, obs.summary
    origin = file_origin(ws_ctx, "01_input/sp.inp")
    assert origin.keys and {k.status for k in origin.keys} == {"unchanged"}
    assert "&SYSTEM/CUTOFF" in {k.key for k in origin.keys}
    path = ws_ctx.workspace.root / "01_input" / "sp.inp"
    path.write_text(path.read_text().replace(" CUTOFF\n  70.", " CUTOFF\n  30."))
    edited = file_origin(ws_ctx, "01_input/sp.inp")
    cutoff = next(k for k in edited.keys if k.key == "&SYSTEM/CUTOFF")
    assert cutoff.status == "changed" and cutoff.value == "30."
    assert any(f.id.startswith("INPUTSET_VALUE_") for f in edited.findings)


# (the hand edit, the finding grompp raises). grompp is the last gate before dynamics: an
# edited value is on record there, with the call, not after the run.
GATE = [
    ((r"^integrator\s*=.*$", "integrator = steep"), "INPUTSET_VALUE_FIXED"),
]


@pytest.mark.parametrize("edit,finding", GATE)
def test_the_gate_reports_the_edit_before_the_run(ws_ctx, edit, finding):
    """A stage's file edited after it was rendered is said before its run, on the record."""
    from tests.conftest import (
        GROMACS_FIXTURES,
        NVT_STAGE,
        approved_study,
        compiles,
        planted_complex,
    )

    ws = ws_ctx.workspace
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"})
    assert prepared.ok, prepared.summary
    _edit(ws, *edit, path=prepared.files["mdp"])
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    assert finding in [w.id for w in obs.findings], obs.summary
    event = [ev for ev in ws.ledger.events() if ev.tool == "stage_run"][-1]
    assert finding in event.knowledge_refs


@pytest.mark.parametrize("text", [
    "invalid json", "[]",
    '{"written_by":"inputset_apply","inputset":"gromacs.nvt","values":[]}'])
def test_sidecar_reader_retains_invalid_provenance(tmp_path, text):
    from myrmidon.engines.file_origin import read_sidecar

    (tmp_path / "run.mdp.myrmidon.json").write_text(text)
    result = read_sidecar(tmp_path, "run.mdp")
    assert (result.value, result.unread[0].section) == (None, "provenance")


def test_missing_sidecar_is_distinct_from_unread_sidecar(tmp_path):
    from myrmidon.engines.file_origin import read_sidecar

    result = read_sidecar(tmp_path, "run.mdp")
    assert (result.value, result.unread) == (None, [])


@pytest.mark.parametrize("text", ["invalid json", "[]", '{"written_by":"inputset_apply"}'])
def test_edit_findings_keep_unread_provenance(ws_ctx, text):
    from myrmidon.engines.file_origin import edit_findings

    path = ws_ctx.workspace.stage("input") / "run.mdp"
    path.write_text("nsteps = 100\n")
    path.with_name(path.name + ".myrmidon.json").write_text(text)
    findings = edit_findings(ws_ctx, ws_ctx.workspace.relpath(path))
    assert [(f.id, f.details["section"]) for f in findings] == [
        ("READER_DATA_UNREAD", "provenance")]


@pytest.mark.parametrize("problem", ["changed", "span", "collision"])
def test_a_supplied_copy_does_not_overwrite_or_accept_changed_bytes(tmp_path, problem):
    from hashlib import sha256

    from myrmidon.engines.file_origin import copy_supplied

    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"original")
    digest = sha256(b"original").hexdigest()
    edit = None
    if problem == "changed":
        source.write_bytes(b"changed")
    elif problem == "span":
        edit = {"offset": 0, "old_hex": b"other".hex(), "new_hex": b"new".hex()}
    else:
        target.write_bytes(b"keep")
    with pytest.raises((ValueError, FileExistsError)):
        copy_supplied(source, target, digest, edit=edit)
    assert not target.exists() if problem != "collision" else target.read_bytes() == b"keep"


# (what rendered the file, a key it sets; whether its own word on the key is found): a stage
# template's, else an input set's; a seed or anything this machine holds neither of has none
@pytest.mark.parametrize("protocol_id, key, held", [
    ("gromacs.molecular_dynamics", "dt", True),
    ("box_qmmm_solute", "distance_nm", True),
    ("seed:nm.mdp@0123456789ab", "dt", False),
], ids=["template", "inputset", "neither"])
def test_a_keys_rationale_is_its_template_or_input_sets(ws_ctx, protocol_id, key, held):
    from myrmidon.engines.file_origin import _spec_of

    assert (_spec_of(ws_ctx, protocol_id, key) is not None) is held


# (the file, its text; the finding said of it, whether the check refuses it): what the engine
# would reject is refused for its first blocking finding, what it only flags is said
@pytest.mark.parametrize("name, text, finding, refused", [
    ("run.mdp", "integrator = md\nnsteps = 10\ngen_vel = yes\n", "MDP_RANDOM_SEED", False),
    ("run.inp", "tight_cell", "QM_CELL_NO_VACUUM", True),
], ids=["advisory", "blocking"])
def test_a_checked_file_is_refused_only_for_a_blocking_finding(ws_ctx, monkeypatch, name, text,
                                                               finding, refused):
    from tests.conftest import FIXTURES
    from tests.unit.engines.mimic.test_cpmd_input import TIGHT_CELL_INPUT

    from myrmidon.engines.file_origin import FileCheckRequest, check_file

    monkeypatch.setenv("PP_LIBRARY_PATH", str(FIXTURES / "cpmd" / "pp_library"))
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / name).write_text(TIGHT_CELL_INPUT if text == "tight_cell" else text)
    if name.endswith(".inp"):  # the spin a CPMD input is checked under
        (stage / f"{name}.myrmidon.json").write_text('{"multiplicity": 1}')
    report = check_file(ws_ctx, FileCheckRequest(path=f"{stage.name}/{name}"))
    assert (finding in {f.id for f in report.findings}, report.ok,
            report.error.code if report.error else None) == (
        True, not refused, finding if refused else None)
