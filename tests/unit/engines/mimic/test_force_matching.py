"""Force matching against MiMiC reference forces (engines/mimic/dataset.py,
force_matching.py), on the recorded acetone dataset (tests/fixtures/force_matching)."""

import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parents[3] / "fixtures"
FM = FIXTURES / "force_matching"
SUBCOMMANDS = ["json2h5", "fmcheck", "fm", "compare-top", "fitlj"]


@pytest.fixture
def fm_ctx(ws_ctx, engine):
    """A study holding the recorded dataset, its engines answering as they did on it."""
    root = ws_ctx.workspace.root / "inputs"
    shutil.copytree(FM, root)
    for name in ("converged", "unconverged"):
        shutil.copy(FIXTURES / "cpmd_singlepoint" / f"{name}.out", root / f"{name}.out")
    ws_ctx.engines["mimicpy"].subcommands = SUBCOMMANDS
    engine.answer("mimicpy", "json2h5", stdout=(FM / "json2h5.out").read_text(),
                  writes={"-o": FM / "reference.h5"})
    engine.answer("mimicpy", "fmcheck", stdout=(FM / "fmcheck_aligned.out").read_text())
    engine.answer("gromacs", "grompp", writes={"-o": "run input\n"})
    engine.answer("gromacs", "mdrun", writes={"-o": FM / "parent_rerun.trr"})
    return ws_ctx


def _negated(root: Path) -> str:
    """The recorded reference with its forces' sign flipped: what a reference storing the
    energy gradient holds."""
    import h5py

    shutil.copy(root / "reference.h5", root / "gradient.h5")
    with h5py.File(root / "gradient.h5", "r+") as f:
        for key in f:
            rows = f[key]["atoms"][:]
            rows["force"] *= -1
            f[key]["atoms"][...] = rows
    return "inputs/gradient.h5"


def _request(root: Path, target=(), **source):
    from myrmidon.engines.fitting import DatasetRequest

    piece = {"references": ["inputs/FMTRAJECTORY.json"], "trajectories": ["inputs/reference.trr"],
             "logs": ["inputs/converged.out"], "qm_input": "inputs/reference.inp"}
    if "cpmd_input" in source:  # the key a source named its QM input by before
        del piece["qm_input"]
    return DatasetRequest(name="reference", topology="inputs/acetone_equilibrated.top",
                          coords="inputs/acetone_equilibrated.gro", selection="inputs/sele.dat",
                          index="inputs/index.ndx", parameters="inputs/reference.mdp",
                          held_out_fraction=0.3, target=list(target),
                          sources=[{**piece, **source}])


# (what the request and its source state, how fmcheck answers, how json2h5 ends) -> the
# refusal's code
@pytest.mark.parametrize("source,fmcheck,converted,code", [
    ({}, "fmcheck_shifted.out", 0, "FM_FRAME_ALIGNMENT_MISMATCH"),
    ({"burn_in_frames": 3}, "fmcheck_aligned.out", 0, "FM_NO_TRAINING_FRAMES"),
    ({"logs": ["inputs/unconverged.out"]}, "fmcheck_aligned.out", 0, "FM_SCF_UNCONVERGED"),
    ({"references": ["gradient"]}, "fmcheck_aligned.out", 0, "FM_FORCE_SIGN_INVERTED"),
    # a reference the converter does not read is no reference, whatever file stands there
    ({}, "fmcheck_aligned.out", 1, "FM_REFERENCE_UNREAD"),
    # a fitted molecule none of whose atoms the reference forces are on
    ({"target": ["SOL"]}, "fmcheck_aligned.out", 0, "FM_TARGET_NOT_IN_REGION"),
])
def test_a_dataset_that_would_mislead_a_fit_is_refused(fm_ctx, engine, source, fmcheck,
                                                       converted, code):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.mimic.dataset import assemble

    root = fm_ctx.workspace.root / "inputs"
    engine.answer("mimicpy", "fmcheck", stdout=(FM / fmcheck).read_text())
    if converted:
        engine.answer("mimicpy", "json2h5", returncode=converted)
    if source.get("references") == ["gradient"]:
        source = {"references": [_negated(root)]}
    with pytest.raises(Refused) as refused:
        assemble(fm_ctx, _request(root, **source), fm_ctx.workspace.root / "dataset")
    assert [f.id for f in refused.value.findings] == [code]


# (the QM cell's edge where the source's input states another, what the source states) ->
# the least distance of a QM atom from the cell's wall, stated whatever it is: negative
# where an atom lies outside. The second source names its QM input by the older key
@pytest.mark.parametrize("cell,source,vacuum", [
    (None, {}, 5.926), ("12.0", {"cpmd_input": "inputs/reference.inp"}, -3.174)])
def test_a_dataset_is_split_into_blocks_and_measured_on_the_parent_force_field(
        fm_ctx, cell, source, vacuum):
    from myrmidon.engines.mimic.dataset import assemble

    root = fm_ctx.workspace.root / "inputs"
    if cell:
        deck = root / "reference.inp"
        deck.write_text(deck.read_text().replace("21.1 1.0 1.0", f"{cell} 1.0 1.0"))
    obs = assemble(fm_ctx, _request(root, **source), fm_ctx.workspace.root / "dataset")
    found = obs.result
    roles = {role: len(atoms) for role, atoms in found.roles.items()}
    groups = {g.group for g in found.training.groups}

    assert (found.training_frames, found.held_out_frames, roles, found.hirshfeld_available) == (
        [0, 1], [2], {"target_heavy": 4, "target_hydrogen": 6}, False)
    assert {"FM_HIRSHFELD_ZERO"} == {f.id for f in obs.findings}
    assert found.max_scf_criterion_au == pytest.approx(1e-5)
    assert (obs.ok, found.min_vacuum_bohr) == (True, pytest.approx(vacuum, abs=1e-3))
    assert {"target_heavy", "target_hydrogen", "component:ACT", "atomtype:hc"} <= groups
    assert 0 < found.training.relative_force_rmse < 1 and 0 < found.esp_relative_error < 1
    assert found.equivalence_candidates == [
        ["ACT1:C2", "ACT1:C3"], [f"ACT1:H{i}" for i in range(1, 7)]]


def _copies(root: Path, *names: str) -> list[str]:
    """The recorded reference under each name, each copy's bytes its own (an attribute naming
    it), so no two are one source's content."""
    import h5py

    for name in names:
        shutil.copy(root / "reference.h5", root / f"{name}.h5")
        with h5py.File(root / f"{name}.h5", "r+") as f:
            f.attrs["copy"] = name
    return [f"inputs/{name}.h5" for name in names]


def _grouped(root: Path, *windows: dict, names=("a", "b", "c"), state=None, split=True):
    """A dataset request of one source per window, each a copy of the recorded reference
    named after its window's group unless the window names its own reference."""
    from myrmidon.engines.fitting import DatasetRequest

    copies = dict(zip(names, _copies(root, *names), strict=True))
    sources = [{"references": [w.pop("reference", copies.get(w["group"]))],
                "trajectories": ["inputs/reference.trr"], "qm_input": "inputs/reference.inp",
                **w} for w in windows]
    return DatasetRequest(name="reference", topology="inputs/acetone_equilibrated.top",
                          coords="inputs/acetone_equilibrated.gro", selection="inputs/sele.dat",
                          index="inputs/index.ndx", parameters="inputs/reference.mdp",
                          sources=sources, target=["ACT"],
                          state={"net_charge": 0, **(state or {})} if split else None,
                          split={"groups": {"a": {"role": "training"},
                                            "b": {"role": "selection"},
                                            "c": {"role": "final"}}} if split else None)


_SPLIT = ({"group": "a", "end_frame": 2}, {"group": "b", "end_frame": 1},
          {"group": "c", "burn_in_frames": 2})


@pytest.mark.parametrize("reference,converted", [
    ("inputs/c.h5", []),
    pytest.param("inputs/FMTRAJECTORY.json", ["dataset/source2_0.h5"], id="converted-source"),
    pytest.param("source/FMTRAJECTORY.json", ["dataset/source2_0.h5"],
                 id="converted-sibling-source"),
])
def test_a_grouped_split_pools_training_then_selection_and_seals_the_final_groups(
        fm_ctx, reference, converted):
    """The candidates' reference and trajectory hold the training frames, then the
    selection's; the final group's frames are in a sealed pair of their own, whose hashes
    the dataset records."""
    from dataclasses import replace

    import h5py
    from tests.unit.workflows.test_force_matching import CALIBRATION, criteria

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol
    from myrmidon.core.workspace import Workspace
    from myrmidon.engines.mimic.dataset import assemble
    from myrmidon.execution.files import FileReadRequest, read_file

    ws = fm_ctx.workspace
    root = ws.root
    sibling = Workspace.create(root.parent / "source", "source", origin=ws.origin)
    shutil.copy(root / "inputs" / "FMTRAJECTORY.json", sibling.root)
    request = _grouped(root / "inputs", *map(dict, _SPLIT))
    request.sources[-1].references = [reference]
    source = ws.resolve(reference)
    found = assemble(fm_ctx, request, root / "dataset").result
    with h5py.File(root / found.reference, "r") as f:
        pooled = len(f)
    assert (found.training_frames, found.held_out_frames, pooled, found.final_frames) == (
        [0, 1], [2], 3, 1)
    assert [(g.group, g.role, g.frames) for g in found.groups] == [
        ("a", "training", [0, 1]), ("b", "selection", [0]), ("c", "final", [2])]
    assert (found.independence, found.groups[0].chemical_state) == (
        "independent_sources", "QM charge +0, multiplicity 1")
    assert found.sealed == {f"dataset/final_sealed.{x}": sha256_file(root / "dataset" /
                                                                     f"final_sealed.{x}")
                            for x in ("h5", "trr")}
    assert set(found.sealed_sources) == {str(source), *(
        str(root / name) for name in ("inputs/reference.trr", *converted))}

    write_protocol(ws, SimulationSpec(criteria=criteria(0.1),
                                      workflow={"kind": "force_matching", "design": CALIBRATION}))
    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=found))
    obs = read_file(replace(fm_ctx, workspace=sibling), FileReadRequest(path=str(source)))
    assert (obs.ok, obs.error.code if obs.error else None) == (False, "FILE_SEALED")


# (the sealed or bundled file altered after it was hashed) -> the evaluation's refusal, None
# when it scores
@pytest.mark.parametrize("altered,code", [
    ("", None), ("dataset/final_sealed.h5", "FM_SEALED_SPLIT_ALTERED"),
    ("final/bundle/fit_001.r0.top", "FM_TOPOLOGY_BUNDLE_BROKEN")])
def test_a_frozen_candidate_is_scored_beside_its_parent_on_the_sealed_final_frames(
        fm_ctx, engine, altered, code):
    """The selected revision is staged as a bundle of its own, and that bundle and the
    parent topology are rerun on the sealed final frames, scored over all of them and each
    final group's."""
    from myrmidon.core.fitting import FrozenEvaluationSummary
    from myrmidon.core.tool import Refused
    from myrmidon.engines.fitting import FitRequest
    from myrmidon.engines.mimic.dataset import assemble
    from myrmidon.engines.mimic.force_matching import MATCHER, run_fit

    root = fm_ctx.workspace.root
    data = assemble(fm_ctx, _grouped(root / "inputs", *map(dict, _SPLIT)), root / "dataset").result
    engine.answer("mimicpy", "fm", writes=FITS["charges"])
    engine.answer("gromacs", "mdrun", writes={"-o": FM / "fit_charges" / "verification.trr"})
    fit = run_fit(fm_ctx, FitRequest(dataset="reference", stage="charges"), data, None,
                  "fit_001.r0", root / "fit_001.r0").result
    staged = MATCHER.freeze(fm_ctx, root / fit.topology, root / "final" / "bundle")
    frozen = FrozenEvaluationSummary(
        dataset=data.name, final_sha256=data.final_sha256(), selected_fit=fit.fit,
        parent_topology_sha256="", topology=f"final/bundle/{staged[0].path}",
        bundle="final/bundle", bundle_files={a.path: a.sha256 for a in staged},
        bundle_manifest_sha256="", final_frames=data.final_frames)
    engine.answer("gromacs", "mdrun", writes={"-o": FM / "parent_rerun.trr"})
    engine.then("gromacs", "mdrun", writes={"-o": FM / "fit_charges" / "verification.trr"})
    if altered:
        with (root / altered).open("ab") as sealed:
            sealed.write(b"\0")
    try:
        scored_obs = MATCHER.evaluate(fm_ctx, data, frozen, root / "final")
    except Refused as exc:
        assert [f.id for f in exc.findings] == [code]
        return

    assert {a.path for a in scored_obs.artifacts if a.role == "fm_rerun"} == {
        "final/final_rerun/parent.trr", "final/final_rerun/candidate.trr"}
    scored = scored_obs.result
    assert [(c.group, c.parent.frames, c.candidate.frames) for c in scored.final] == [
        ("all", 1, 1), ("c", 1, 1)]
    # the charges moved: the candidate's potential is not the parent's
    assert scored.final[0].esp_relative_error[0] != scored.final[0].esp_relative_error[1]
    assert scored.worst_group.startswith("all/") and scored.worst_regression is not None


# (the sources' windows, the reference state changes, None for no split) -> the refusal's code
@pytest.mark.parametrize("windows,state,code", [
    # one reference under two names is one source's content, its frames in two roles
    (({"group": "a", "end_frame": 2}, {"group": "b", "reference": "inputs/a.h5"},
      _SPLIT[2]), {}, "FM_SPLIT_OVERLAP"),
    ((*_SPLIT[:2], {"group": "c", "burn_in_frames": 3}), {}, "FM_SPLIT_INCOMPLETE"),
    ((*_SPLIT[:2], {"group": "z", "reference": "inputs/c.h5"}), {}, "FM_SPLIT_INCOMPLETE"),
    # a group named without a split would be read as an open split's training
    (({"group": "a"},), None, "FM_SPLIT_INCOMPLETE"),
    (_SPLIT, {"multiplicity": 3}, "FM_ELECTRONIC_STATE_MISMATCH"),
    (_SPLIT, {"net_charge": 1}, "FM_ELECTRONIC_STATE_MISMATCH"),
])
def test_a_grouped_split_that_would_let_a_role_see_another_is_refused(fm_ctx, windows, state,
                                                                      code):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.mimic.dataset import assemble

    root = fm_ctx.workspace.root
    with pytest.raises(Refused) as refused:
        request = _grouped(root / "inputs", *map(dict, windows), state=state,
                           split=state is not None)
        assemble(fm_ctx, request, root / "dataset")
    assert [f.id for f in refused.value.findings] == [code]


# (each source's content and window, the split's separation; whether it leaks, whether it
# splits one trajectory into blocks): content shared is one trajectory, whose blocks in two
# roles lie the separation the split states apart; a conformer stays in one role
@pytest.mark.parametrize("sources,separation,conformers,leaks,blocks", [
    ((("x", 0, None), ("y", 0, None), ("z", 0, None)), 0, {}, False, False),
    ((("x", 0, 10), ("x", 5, None), ("z", 0, None)), 0, {}, True, False),
    ((("x", 0, 10), ("x", 15, None), ("z", 0, None)), 0, {}, True, True),
    ((("x", 0, 10), ("x", 15, None), ("z", 0, None)), 5, {}, False, True),
    ((("x", 0, 10), ("x", 12, None), ("z", 0, None)), 5, {}, True, True),
    ((("x", 0, None), ("y", 0, None), ("z", 0, None)), 0, {"a": "c1", "c": "c1"}, True,
     False),
])
def test_a_split_keeps_each_trajectory_block_and_conformer_to_one_role(
        sources, separation, conformers, leaks, blocks):
    from myrmidon.engines.fitting import DatasetSource, GroupedSplit, split_leaks

    split = GroupedSplit(groups={g: {"role": role, "conformer": conformers.get(g, "")}
                                 for g, role in zip("abc", ("training", "selection", "final"),
                                                    strict=True)},
                         block_separation_frames=separation)
    named = [DatasetSource(references=[f"{content}.h5"], trajectories=["t.trr"], group=g,
                           burn_in_frames=start, end_frame=end)
             for g, (content, start, end) in zip("abc", sources, strict=True)]
    said, split_blocks = split_leaks(named, split, [{c} for c, _, _ in sources])
    assert (bool(said), split_blocks) == (leaks, blocks)


# (a stage, the recorded fm outputs it wrote) -> what its revision states
FITS = {
    "charges": {"resp_acetone.itp": FM / "fit_charges" / "resp_acetone.itp",
                "resp_acetone_equilibrated.top":
                    FM / "fit_charges" / "resp_acetone_equilibrated.top",
                "fm.log": FM / "fit_charges" / "fm.log"},
    "bonded": {"opt_acetone.itp": FM / "fit_bonded" / "opt_acetone.itp",
               "check_acetone_equilibrated.top":
                   FM / "fit_bonded" / "check_acetone_equilibrated.top",
               "fm.log": FM / "fit_bonded" / "fm.log"},
}


def _fitted(ctx, engine, stage, **request):
    from myrmidon.engines.fitting import FitRequest
    from myrmidon.engines.mimic.dataset import assemble
    from myrmidon.engines.mimic.force_matching import run_fit

    root = ctx.workspace.root
    data = assemble(ctx, _request(root / "inputs"), root / "dataset").result
    engine.answer("mimicpy", "fm", writes=FITS[stage])
    engine.answer("gromacs", "mdrun", writes={"-o": FM / f"fit_{stage}" / "verification.trr"})
    return data, run_fit(ctx, FitRequest(dataset="reference", stage=stage, **request), data,
                         None, "fit_001.r0", root / "fit_001.r0")


@pytest.mark.parametrize("stage", ["charges", "bonded"])
def test_a_revision_states_what_the_engines_rerun_of_its_topology_reproduces(fm_ctx, engine,
                                                                             stage):
    from myrmidon.analysis.viz.scene import AtomVectorManifest

    data, obs = _fitted(fm_ctx, engine, stage)
    fit = obs.result
    moved = {s.term for s in fit.shifts}
    vectors = AtomVectorManifest.model_validate_json(
        (fm_ctx.workspace.root / fit.vectors).read_text())
    fm = engine.argv("mimicpy", "fm")[0]

    assert (obs.ok, [f.id for f in obs.findings], len(vectors.atoms)) == (True, [], 10)
    # the classical rerun fm subtracts is the partner's compile, never the coupled deck
    assert (Path(fm[fm.index("-mdp") + 1]).name, fm[fm.index("-n_processes") - 1]) == (
        "rerun.mdp", {"charges": "-dresp", "bonded": "-opt_ff"}[stage])
    if stage == "charges":  # D-RESP moves the charges and the potential, not the forces
        assert (fit.force_closure_error, moved) == (None, {"charge"})
        assert fit.esp_relative_error < data.esp_relative_error
    else:  # the bonded terms move, and the written topology reproduces the fitted model
        assert fit.force_closure_error == 0.0 and {"bond", "angle"} <= moved
        assert fit.training.relative_force_rmse < data.training.relative_force_rmse


def test_a_charge_fit_is_not_restrained_toward_absent_hirshfeld_charges(fm_ctx, engine):
    from myrmidon.core.tool import Refused

    with pytest.raises(Refused) as refused:
        _fitted(fm_ctx, engine, "charges", settings={"reference_charges": None})
    assert [f.id for f in refused.value.findings] == ["FM_HIRSHFELD_ZERO"]


def test_the_fit_input_states_each_keys_source(tmp_path):
    from myrmidon.core.fitting import DatasetSummary
    from myrmidon.engines.fitting import FitRequest
    from myrmidon.engines.mimic.dataset import method
    from myrmidon.engines.mimic.force_matching import fit_input

    data = DatasetSummary(name="d", reference="r", trajectory="t", topology="p", coords="c",
                          selection="s", index="i", parameters="m", frames=4,
                          training_frames=[0, 1, 2], held_out_frames=[3],
                          frame_weights={"2": 0.5})
    request = FitRequest(dataset="d", stage="charges", grid={"wv": [0.1, 1.0]},
                         settings={"we": 0.1, "eq_atoms": None})
    values, origin = fit_input(request, data, method(), tmp_path)

    assert {k: (values.get(k), origin.get(k)) for k in ("frames", "wv", "we", "wq", "eq_atoms",
                                                       "frame_weights_file")} == {
        "frames": ([0, 3, 1], "dataset:d"), "wv": ([0.1, 1.0], "call:grid"),
        "we": (0.1, "call:settings"), "wq": (100000.0, "method:mimic_force_matching#wq"),
        "eq_atoms": (None, None), "frame_weights_file": ("frame_weights.dat", "dataset:d")}
    assert (tmp_path / "frame_weights.dat").read_text() == "0 1.0\n1 1.0\n2 0.5\n"


# (the stage, the force closure the rerun measured, advisory) -> (kept, its error, findings)
@pytest.mark.parametrize("stage,closure,advisory,found", [
    ("bonded", 0.01, False, (True, None, [])),
    ("bonded", 0.2, False, (False, "FM_CLOSURE_FAILED", [])),
    ("bonded", 0.2, True, (True, None, ["FM_CLOSURE_FAILED"])),
    ("bonded", None, False, (False, "FM_CLOSURE_FAILED", [])),
    ("charges", None, False, (True, None, [])),
])
def test_a_revision_whose_topology_does_not_reproduce_its_fit_fails(stage, closure, advisory,
                                                                    found):
    from myrmidon.core.fitting import FitSummary, ForceErrors
    from myrmidon.engines.mimic.dataset import method
    from myrmidon.engines.mimic.force_matching import revision_observation

    fit = FitSummary(fit="fit_001.r0", dataset="d", stage=stage, topology="t",
                     esp_relative_error=0.1, force_closure_error=closure,
                     training=ForceErrors(frames=2, force_rmse=1.0, relative_force_rmse=0.1))
    obs = revision_observation(fit, [], [], method(), advisory)
    assert (obs.ok, obs.error.code if obs.error else None, [f.id for f in obs.findings]) == found


# (the fitted QM charges' change, on which atoms) -> the findings
@pytest.mark.parametrize("change,found,spread", [
    ({}, [], {}),
    ({0: 0.01}, ["FM_CHARGE_CONSERVATION_FAILED"], {}),
    ({0: 0.01, 1: -0.01}, ["FM_CHARGE_CONSERVATION_FAILED"], {}),
    ({2: 0.01, 3: -0.01}, [], {}),
    ({2: 0.0002, 3: -0.0002, 4: -0.3}, ["FM_CHARGE_CONSERVATION_FAILED"], {}),
    # one fitted charge for two atoms whose parent charges were opposite
    ({2: -0.3, 3: 0.3}, [], {"A2, A3, A4": 0.6}),
])
def test_a_charge_revision_conserves_the_region_and_its_boundary(change, found, spread):
    from types import SimpleNamespace

    import numpy as np

    from myrmidon.engines.mimic.dataset import method
    from myrmidon.engines.mimic.force_matching import charge_findings, equivalence_spread

    parent = np.array([0.1, -0.1, 0.3, -0.3, 0.0])
    fitted = parent.copy()
    for i, dq in change.items():
        fitted[i] += dq
    labels = [f"A{i}" for i in range(5)]
    roles = {"boundary_buffer": [0, 1], "target_heavy": [2, 3, 4]}
    regions = [SimpleNamespace(charges=q, labels=labels) for q in (parent, fitted)]

    assert [f.id for f in charge_findings(*regions, roles, method())] == found
    assert equivalence_spread(*regions, roles) == pytest.approx(spread)


LJ = FM / "fit_lj"


# (the quantities held) -> the holds fitlj is handed
@pytest.mark.parametrize("hold,holds", [([], []), (["epsilon"], ["o_FM:eps"])])
def test_a_repulsion_fit_clones_its_atoms_types_and_states_its_identifiability(
        fm_ctx, engine, hold, holds):
    from myrmidon.engines.fitting import FitRequest
    from myrmidon.engines.mimic.dataset import assemble
    from myrmidon.engines.mimic.force_matching import run_fit

    root = fm_ctx.workspace.root
    data = assemble(fm_ctx, _request(root / "inputs"), root / "dataset").result
    # the clone held to the parent's forces, then the fitted topology's own rerun
    engine.answer("gromacs", "mdrun", writes={"-o": FM / "structure_rerun.trr"})
    engine.then("gromacs", "mdrun", writes={"-o": FM / "structure_rerun.trr"})
    engine.then("gromacs", "mdrun", writes={"-o": LJ / "verification.trr"})
    engine.answer("mimicpy", "fitlj", stdout=(LJ / "fitlj.out").read_text(), writes={
        "lj_fit/lj_fit_report.json": LJ / "lj_fit_report.json",
        "ACT_LJ_atomtypes.itp": LJ / "ACT_LJ_atomtypes.itp"})
    obs = run_fit(fm_ctx, FitRequest(dataset="reference", stage="lj", lj_atoms=[4], hold=hold),
                  data, None, "fit_001.r0", root / "fit_001.r0")
    argv = engine.argv("mimicpy", "fitlj")[0]
    fit = obs.result

    assert (obs.ok, [f.id for f in obs.findings]) == (True, [])
    assert fit.identifiability.condition_number > 1 and fit.identifiability.singular_values
    assert (argv[argv.index("-types") + 1], Path(argv[argv.index("-ffnb") + 1]).name) == (
        "o_FM", "ACT_LJ_atomtypes.itp")
    assert [argv[i + 1] for i, w in enumerate(argv) if w == "-hold"] == holds
    assert "4" in argv[argv.index("-targets") + 1].split(",")
    assert {s.quantity for s in fit.shifts if s.term == "lennard_jones"} == {
        "sigma_nm", "epsilon_kj_mol"}
    assert fit.identifiability.pair_force_balance is not None


# (a residual on the fitted atom and on its shell, per frame) -> its action-reaction balance
@pytest.mark.parametrize("fitted,shell,balance", [
    ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 0.0),  # a pair force: equal and opposite
    ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),  # a net force on the fitted atom alone
    ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),  # the shell pulled the same way
])
def test_a_residual_that_no_pair_term_removes_is_told_from_one_that_one_does(fitted, shell,
                                                                            balance):
    import numpy as np

    from myrmidon.engines.mimic.force_matching import pair_force_balance

    residual = np.array([[fitted, shell, [5.0, 5.0, 5.0]]] * 2)  # the third atom is outside
    assert pair_force_balance(residual, [0, 1], [0]) == pytest.approx(balance)


# (each shift: term, quantity, parent, fitted) -> the largest equilibrium moves stated: a bond
# length's as a fraction of the parent's, an angle's in degrees; a force constant's far
# larger change in its own unit is no geometry
@pytest.mark.parametrize("shifts,found", [
    ([("bond", "kb", 250000.0, 260000.0)], {}),
    ([("bond", "b0_nm", 0.150, 0.165), ("bond", "b0_nm", 0.100, 0.095),
      ("bond", "kb", 250000.0, 260000.0), ("angle", "theta0_rad", 1.9, 1.8)],
     {"bond": ("C1-C2", 0.1), "angle": ("C1-C2", -5.7296)}),
])
def test_a_revisions_largest_equilibrium_moves_are_stated_in_their_own_measure(shifts, found):
    from myrmidon.core.fitting import ParameterShift
    from myrmidon.engines.mimic.force_matching import equilibrium_shifts

    stated = equilibrium_shifts([ParameterShift(term=t, atoms=["C1", "C2"], quantity=q,
                                                parent=a, fitted=b) for t, q, a, b in shifts])
    assert stated == {term: (atoms, pytest.approx(move, abs=1e-4))
                      for term, (atoms, move) in found.items()}


def _region(bonds, angles, impropers, pairs):
    """A QM region as MiMiCPy reads its bonded rows: (atoms, function, parameters) each."""
    from types import SimpleNamespace

    import numpy as np

    rows = {term: [{"atoms": atoms, "function": f, "parameters": p, "involves_mm": False}
                   for atoms, f, p in found]
            for term, found in (("bonds", bonds), ("angles", angles), ("dihedrals", impropers))}
    topology = SimpleNamespace(get_pairs=lambda mol: [list(range(pairs))] * 3 if pairs else None)
    return SimpleNamespace(labels=["C1", "C2", "O1", "H1"], molecules=["M"] * 4,
                           charges=np.zeros(4), qm=SimpleNamespace(
                               qm_interactions=rows, top=SimpleNamespace(topol_dict=topology)))


BOND = ([0, 1], 1, [0.150, 250000.0])
ANGLE = ([0, 1, 2], 1, [1.9, 400.0])
IMPROPER = ([0, 1, 2, 3], 4, [180.0, 4.6, 2.0])


# (the fitted bond, angle, impropers, pairs) -> what the fitted parameters say of themselves
@pytest.mark.parametrize("bond,angle,impropers,pairs,found", [
    (BOND, ANGLE, [IMPROPER], 2, []),
    (([0, 1], 1, [0.150, -10.0]), ANGLE, [IMPROPER], 2, ["FM_NEGATIVE_FORCE_CONSTANT"]),
    # an equilibrium bond length moved from the parent's is a parameter shift, no finding
    (([0, 1], 1, [0.200, 250000.0]), ANGLE, [IMPROPER], 2, []),
    (BOND, ([0, 1, 2], 1, [3.3, 400.0]), [IMPROPER], 2, ["FM_GEOMETRY_OUT_OF_RANGE"]),
    (BOND, ANGLE, [], 2, ["FM_IMPROPERS_ALTERED"]),
    (BOND, ANGLE, [IMPROPER], 1, ["FM_IMPROPERS_ALTERED"]),
])
def test_a_fitted_parameter_set_that_is_unphysical_says_so(bond, angle, impropers, pairs, found):
    from myrmidon.engines.mimic.dataset import method
    from myrmidon.engines.mimic.force_matching import physicality

    parent = _region([BOND], [ANGLE], [IMPROPER], 2)
    fitted = _region([bond], [angle], impropers, pairs)
    assert [f.id for f in physicality(parent, fitted, method())] == found


# (the QM input's &ATOMS) -> what a source's references are said to leave unfitted
@pytest.mark.parametrize("atoms,found", [
    ("", []),
    (" CONSTRAINTS\n  FIX BONDS\n  1\n  1 2\n END CONSTRAINTS\n", ["FM_QM_BONDS_CONSTRAINED"]),
])
def test_a_constrained_qm_bond_is_said_to_leave_no_force_to_fit(tmp_path, atoms, found):
    from myrmidon.engines.mimic.dataset import _Source, _source_findings

    deck = tmp_path / "cpmd.inp"
    deck.write_text(f"&CPMD\n MIMIC\n&END\n&ATOMS\n{atoms}&END\n")
    source = _Source([], [], {}, 1.0, deck, [], set())
    assert [f.id for f in _source_findings(source)] == found


# (what the job's directory holds when it ends) -> (collected ok, its error, whether the
# frozen candidate it was evaluating is carried)
@pytest.mark.parametrize("left,found", [
    (("plan", "record"), (True, None, False)),
    (("plan",), (False, "FM_FIT_FAILED", False)),
    (("evaluation",), (False, "FM_FIT_FAILED", True)),
    ((), (False, "FM_FIT_FAILED", False)),
])
def test_a_fit_job_is_collected_from_the_record_it_wrote(ws_ctx, tmp_path, left, found):
    import json
    from types import SimpleNamespace as NS

    from myrmidon.core.fitting import FitSummary, FrozenEvaluationSummary
    from myrmidon.core.observation import JobState, Observation
    from myrmidon.engines.mimic.force_matching import FIT_RECORD, PLAN, collect_fit

    fit = FitSummary(fit="fit_001.r0", dataset="d", stage="bonded", topology="t.top")
    frozen = FrozenEvaluationSummary(
        dataset="d", final_sha256=["x"], selected_fit="fit_001.r0", parent_topology_sha256="p",
        topology="b/t.top", bundle="b", bundle_files={}, bundle_manifest_sha256="m",
        final_frames=1)
    written = {
        "plan": (PLAN, json.dumps({"fit_id": fit.fit})),
        "evaluation": (PLAN, json.dumps({"frozen": frozen.model_dump(mode="json")})),
        "record": (FIT_RECORD, Observation(ok=True, summary="fitted",
                                           result=fit).model_dump_json())}
    for name in left:
        (tmp_path / written[name][0]).write_text(written[name][1])
    obs = collect_fit(ws_ctx, NS(spec=NS(cwd=str(tmp_path)), job_id="j1"), JobState.FAILED, 1)

    assert (obs.ok, obs.error.code if obs.error else None, obs.result == frozen) == found
    assert obs.ok is (obs.result == fit)
