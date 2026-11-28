"""A copy stands for a supplied file only as its approved bytes or the recorded splices a
preparation of its stage wrote under the protocol as it stands."""

import json
import shutil

import pytest
from tests.conftest import write_study

from myrmidon.core.artifacts import Splice, sha256_file
from myrmidon.core.lineage import stage_files
from myrmidon.core.mandate import read_mandate, record_approval
from myrmidon.core.simulation import read_protocol
from myrmidon.core.supplied import supplied_identity
from myrmidon.core.tool import REGISTRY


def _forged(ws, prepared, pin, where):
    """A self-consistent copy and splice record of an edit no preparation made."""
    original = ws.resolve(pin.path).read_bytes()
    at = original.index(b"  70\n")
    forgery = Splice(at, b"  70\n", b"  10\n", ("&SYSTEM/CUTOFF",))
    target = prepared if where == "in_place" else ws.root / "forged" / "input.inp"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target != prepared:
        shutil.copy(prepared, target)
    target.chmod(0o644)
    target.write_bytes(original[:at] + forgery.new + original[at + len(forgery.old):])
    sidecar = target.with_name(target.name + ".myrmidon.json")
    if sidecar.exists():
        sidecar.chmod(0o644)
    sidecar.write_text(json.dumps({"source_sha256": pin.sha256, "sha256": sha256_file(target),
                                   "splices": [forgery.record()]}))
    return target


def _prepared(study):
    ws = study.workspace
    REGISTRY.call("stage_prepare", study, {"stage": "supplied",
                                           "overrides": {"&SYSTEM/CUTOFF": "90."}})
    pin = read_protocol(ws).stage("supplied").seed.deck("cpmd_input").pin
    return ws.resolve(stage_files(ws, "supplied")["cpmd_input"]), pin


# (where a forged copy and record are written, None for the prepared copy itself; whether
# what is submitted stands for its pin)
@pytest.mark.parametrize("forged, holds", [(None, True), ("beside", False), ("in_place", False)])
def test_a_spliced_copy_stands_for_its_pin_only_as_its_preparation_wrote_it(supplied_study,
                                                                            forged, holds):
    ws = supplied_study.workspace
    prepared, pin = _prepared(supplied_study)
    submitted = _forged(ws, prepared, pin, forged) if forged else prepared
    assert supplied_identity(ws, "supplied", submitted, pin) is holds


# (what changes after the preparation; whether its copy still stands for the pin): a
# mandate's ceiling is not what is simulated, a protocol's Hamiltonian is
@pytest.mark.parametrize("changed, holds", [("ceiling", True), ("hamiltonian", False)])
def test_a_copy_stands_while_the_protocol_it_was_prepared_under_stands(supplied_study,
                                                                       changed, holds):
    from myrmidon.core.simulation import write_protocol

    ws = supplied_study.workspace
    prepared, pin = _prepared(supplied_study)
    if changed == "ceiling":
        assert write_study(supplied_study, {
            "revise": True, "reason": "a larger ceiling", "ceiling_core_h": 20}).ok
        record_approval(ws, read_mandate(ws), approver="researcher", via="terminal")
    else:
        spec = read_protocol(ws)
        write_protocol(ws, spec.model_copy(update={"hamiltonian": spec.hamiltonian.model_copy(
            update={"mm": "charmm36"})}))
    assert supplied_identity(ws, "supplied", prepared, pin) is holds
