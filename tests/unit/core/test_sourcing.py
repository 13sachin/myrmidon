"""Where a parameter file's values came from, and what the gates say about it.

A run-parameter file reaching an engine was either rendered from an input set, supplied
by the user, or typed by whoever was driving. The ledger knows which, and the record
says so.
"""

import json
from pathlib import Path

import pytest
from tests.conftest import compiles, prepqm_answers

from myrmidon.core.sourcing import parameter_source
from myrmidon.core.tool import REGISTRY

MDP = (
    "integrator = md\ndt = 0.002\nnsteps = 5000\nconstraints = h-bonds\ncoulombtype = PME\n"
    "tcoupl = v-rescale\ntc-grps = System\ntau_t = 0.1\nref_t = 300\ngen_vel = yes\n"
    "gen_temp = 300\ngen_seed = 42\n"
)


ACETONE_GRO = Path(__file__).parents[2] / "fixtures" / "acetone" / "acetone_stageA_entry.gro"

def _inputs(ws_ctx):
    """conf.gro and topol.top planted as workspace inputs, as a user would."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "conf.gro").write_text("MOCK\n    1\nX\n 1 1 1\n")
    (stage / "topol.top").write_text("; mock topology\n")
    return (
        ws_ctx.workspace.relpath(stage / "conf.gro"),
        ws_ctx.workspace.relpath(stage / "topol.top"),
    )


def _select_qm(ws_ctx, template=None):
    ws = ws_ctx.workspace
    stage = ws.stage("prep")
    for name in ("acetone_stageA_entry.top", "acetone.itp"):  # prepqm sums its charges
        (stage / name.replace("acetone_stageA_entry", "topol")).write_text(
            (Path(__file__).parents[2] / "fixtures" / "acetone" / name).read_text())
    (stage / "conf.gro").write_text(ACETONE_GRO.read_text())
    prepqm_answers(ws_ctx.process, "act")
    call = {
        "topology": ws.relpath(stage / "topol.top"),
        "coords": ws.relpath(stage / "conf.gro"),
        "selections": ["add resname is ACT"],
        "padding_nm": 0.4,
    }
    if template is not None:
        call["template"] = template
    return REGISTRY.call("qm_region", ws_ctx, call)


def _planted(ws_ctx):
    """A file no tool produced: the user's own."""
    gro, _ = _inputs(ws_ctx)
    return gro


def _written(ws_ctx):
    """Typed in the session by whoever was driving."""
    assert REGISTRY.call("file_write", ws_ctx, {"path": "01_input/nvt.mdp", "content": MDP}).ok
    return "01_input/nvt.mdp"


def _rendered(ws_ctx):
    obs = REGISTRY.call("inputset_apply", ws_ctx, {
        "inputset": "gromacs.minimise", "method": "forcefield.amber", "output": "01_input/em.mdp",
        "overrides": {"nsteps": 500}})
    assert obs.ok, obs.summary
    return "01_input/em.mdp"


def _foreign_sidecar(ws_ctx):
    """qm_region writes a sidecar too; only a render's counts as a source."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "cpmd.inp").write_text("&CPMD\n&END\n")
    (stage / "cpmd.inp.myrmidon.json").write_text(
        json.dumps({"charge": 0, "multiplicity": 1, "derived": []}))
    return "01_input/cpmd.inp"


def _derived(ws_ctx):
    """prepqm builds cpmd.inp from a template, and the template carries the functional,
    the cutoff and the coupling — so the question follows the hop."""
    applied = REGISTRY.call("inputset_apply", ws_ctx, {
        "inputset": "cpmd.fm_singlepoint", "method": "qm.blyp_mt",
        "output": "01_input/template.inp",
        "overrides": {"&SYSTEM/CHARGE": "0.0"}})
    assert applied.ok, applied.summary
    obs = _select_qm(ws_ctx, template="01_input/template.inp")
    assert obs.ok, obs.summary
    return next(a.path for a in obs.artifacts if a.role == "cpmd_input")


# (how the file came to be, provenance, sourced, the input set it names, via)
SOURCES = [
    (_planted, "user_input", True, None, []),
    (_written, "authored", False, None, []),
    (_rendered, "inputset", True, "gromacs.minimise", []),
    (_foreign_sidecar, "user_input", True, None, []),
    (_derived, "derived", True, "cpmd.fm_singlepoint", ["01_input/template.inp"]),
]


@pytest.mark.parametrize("make,provenance,sourced,inputset,via", SOURCES,
                         ids=[s[0].__name__.strip("_") for s in SOURCES])
def test_every_parameter_file_says_where_its_values_came_from(ws_ctx, make, provenance,
                                                               sourced, inputset, via):
    origin = parameter_source(ws_ctx.workspace, make(ws_ctx))
    assert (origin.provenance, origin.sourced, origin.inputset) == (provenance, sourced,
                                                                    inputset)
    assert list(origin.via or []) == via


def _mandated(ws_ctx):
    """The protein and ligand under an approved mandate of one NVT stage; grompp answering
    each compile with the -pp it wrote for a stage that restrains nothing."""
    from tests.conftest import GROMACS_FIXTURES, NVT_STAGE, approved_study, planted_complex

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE])


def _run_rendered(ws_ctx):
    """A stage's run, on what its preparation rendered."""
    _mandated(ws_ctx)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"}).ok
    return REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})


def _run_written(ws_ctx):
    """A stage's run, told to read a parameter file somebody typed."""
    _mandated(ws_ctx)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"}).ok
    return REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True,
                                               "inputs": {"mdp": _written(ws_ctx)}})


def _nvt_rendered(ws_ctx):
    gro, top = _inputs(ws_ctx)
    obs = REGISTRY.call("inputset_apply", ws_ctx, {
        "inputset": "gromacs.nvt", "method": "forcefield.amber", "output": "01_input/nvt.mdp",
        "topology": top, "structure": gro, "overrides": {"nsteps": 5000}})
    assert obs.ok, obs.summary
    return "01_input/nvt.mdp"


# Advisory by design: the store has to cover the common recipes before a warning here
# would be anything but noise. (gate call, the advisory it carries)
GATES = [
    (_run_written, "PARAM_UNSOURCED"),
    (_run_rendered, "PARAM_SOURCED"),
]


@pytest.mark.parametrize("call,advisory", GATES, ids=[g[0].__name__.strip("_") for g in GATES])
def test_the_gate_states_the_source_and_does_not_refuse(ws_ctx, call, advisory):
    obs = call(ws_ctx)
    assert obs.ok, obs.summary
    ids = {w.id for w in obs.findings}
    assert advisory in ids and ({"PARAM_SOURCED", "PARAM_UNSOURCED"} - {advisory}).isdisjoint(ids)




@pytest.mark.parametrize("text", ["[]", '{"written_by":"inputset_apply"}',
    '{"written_by":"inputset_apply","inputset":"gromacs.nvt","origin":[1]}'])
def test_malformed_provenance_does_not_claim_an_inputset_source(ws_ctx, text):
    path = ws_ctx.workspace.stage("input") / "run.mdp"
    path.write_text("nsteps = 100\n")
    path.with_name(path.name + ".myrmidon.json").write_text(text)
    source = parameter_source(ws_ctx.workspace, ws_ctx.workspace.relpath(path))
    assert source.provenance != "inputset"
