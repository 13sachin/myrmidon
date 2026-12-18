"""A ligand placement: its spec, compiled to the same stages for every candidate and to a
mandate that holds each refinement's and release's engine keys and pins what was approved."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

#: the template's undecided fields, as a researcher settles them
DECIDED = {"design.regime": "R1", "refinement.force_constant": 1000.0,
           "evaluation.criterion": "gap_exceeds_both_ranges", "figures.contour": "1.5 sigma"}
#: the ligand's atoms as a candidate places them in the maps' frame (Å): its chlorine is
#: named CL1, as a built .gro, which states no elements, names it
LIGAND = [("C1", (16.0, 10.0, 10.0)), ("O1", (17.0, 10.7, 10.0)), ("O2", (17.0, 9.3, 10.0)),
          ("CL1", (14.25, 10.0, 10.0)), ("H1", (17.6, 11.4, 10.0))]
#: the translation each build moves its system by into the box (nm)
BOXED_BY = (0.2, 0.3, 0.4)
#: one candidate's stages after its preparation, its releases by number
PREPARED = ("em", "nvt", "npt", "refine")

#: the ligand's SMILES, its heavy atoms those of ``LIGAND``
SMILES = "OC(=O)Cl"
# (the candidates, releases of each, the reserved map, the candidate whose build moved an
# atom of the ligand apart or swapped two atoms' places (or the receptor the build handed,
# absent), the regime, the stages compiled,
# the fields that kept it from compiling): a regime undecided or site-only compiles no
# candidate stage, the site-only ones without the refinement and releases sections; atoms
# swapped hold the same positions, but no atom its own
CASES = [
    (["placement_a", "placement_b"], 2, "maps/half_2.mrc", {}, "R1",
     [f"{c}_{s}" for c in ("placement_a", "placement_b")
      for s in (*PREPARED, "release_1", "release_2")], []),
    (["a", "b", "c"], 1, None, {}, "R2",
     [f"{c}_{s}" for c in "abc" for s in (*PREPARED, "release_1")], []),
    (["placement_a", "placement_b"], 2, "maps/half_2.mrc", {"placement_b": "moved"}, "R1",
     [], ["design.candidates.placement_b"]),
    (["placement_a", "placement_b"], 2, "maps/half_2.mrc", {"placement_b": "swapped"}, "R1",
     [], ["design.candidates.placement_b"]),
    (["placement_a", "placement_b"], 2, "maps/half_2.mrc", {}, "R3", [], []),
    (["placement_a", "placement_b"], 2, None, {}, "R4", [], []),
    (["placement_a", "placement_b"], 2, "maps/half_2.mrc", {}, None, [], []),
    # a build that hands no selected receptor binds no scored atom: refused before approval
    (["placement_a", "placement_b"], 2, "maps/half_2.mrc", {"receptor": "absent"}, "R1", [],
     ["design.candidates.placement_a", "design.candidates.placement_b"]),
]


def _set(data: dict, path: str, value) -> None:
    *parents, last = path.split(".")
    for part in parents:
        data = data[part]
    data[last] = value


def _ligand_pdb() -> str:
    return "".join(f"HETATM{n:5d} {name:<4} LIG A   1    " + "".join(f"{x:8.3f}" for x in at)
                   + f"  1.00  0.00          {name.rstrip('0123456789'):>2}\n"
                   for n, (name, at) in enumerate(LIGAND, 1))


def _built(ws, candidate: str, how: str | None) -> dict[str, str]:
    """A candidate built with one receptor atom and one water, every atom moved by
    ``BOXED_BY`` into the box; ``moved``: one ligand atom moved further; ``swapped``: its
    carbon and an oxygen in each other's places."""
    at = {name: xyz for name, xyz in LIGAND}
    if how == "swapped":
        at["C1"], at["O1"] = at["O1"], at["C1"]
    rows = [("1ALA", "CA", (12.0, 10.0, 10.0)),
            *(("1LIG", name, (x + 0.4 * (how == "moved" and n == 1), y, z))
              for n, (name, (x, y, z)) in enumerate(at.items())),
            ("2SOL", "OW", (20.0, 12.0, 9.0))]
    gro = f"built\n{len(rows):5d}\n" + "".join(
        f"{residue[0]:>5}{residue[1:]:<5}{name:>5}{n:5d}"
        + "".join(f"{a / 10 + d:8.3f}" for a, d in zip(at, BOXED_BY, strict=True)) + "\n"
        for n, (residue, name, at) in enumerate(rows, 1)) + "   3.00000   3.00000   3.00000\n"
    where = ws.root / f"build_{candidate}"
    where.mkdir()
    files = {"structure": "conf.gro", "topology": "topol.top", "index": "index.ndx"}
    for kind, name in files.items():
        (where / name).write_text(gro if kind == "structure" else f"{kind}\n")
    return {kind: f"build_{candidate}/{name}" for kind, name in files.items()}


@pytest.mark.parametrize("candidates,releases,reserved,moved,regime,stages,problems", CASES)
def test_a_ligand_placement_spec_compiles_to_its_stage_graph_and_mandate(
        ws_ctx, candidates, releases, reserved, moved, regime, stages, problems):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.core.study_spec import spec_model, undecided
    from myrmidon.orchestration.spec import archive_spec, compile_spec, preview_spec, spec_problems
    from myrmidon.workflows import ligand_placement
    from myrmidon.workflows.ligand_placement.measures import BINDINGS

    ws = ws_ctx.workspace
    template = yaml.safe_load((Path(ligand_placement.__file__).parent / "specs"
                               / "ligand_placement.yaml").read_text())
    assert undecided(spec_model(template).model_validate(template)) == list(DECIDED)
    data = copy.deepcopy(template)
    for path, value in {**DECIDED, "design.candidates": {c: f"in/{c}.pdb" for c in candidates},
                        "refinement.gpus": 1, "releases.gpus": 2,
                        "releases.count": releases, "maps.work": "maps/half_1.mrc",
                        "maps.reserved": reserved, "design.regime": regime,
                        "system.states.LIG.smiles": SMILES}.items():
        _set(data, path, value)
    stopped = regime not in ("R1", "R2")  # no candidate is built or run
    if stopped and regime:  # a site-only study refines and releases nothing
        del data["refinement"], data["releases"]
    (ws.root / "in").mkdir()
    (ws.root / "maps").mkdir()
    for c in candidates:
        (ws.root / "in" / f"{c}.pdb").write_text(_ligand_pdb())
    for path in filter(None, (data["maps"]["work"], reserved)):
        (ws.root / path).write_bytes(b"a map")
    systems = {} if stopped else {c: _built(ws, c, moved.get(c)) for c in candidates}
    spec = spec_model(data).model_validate(data)
    archived = archive_spec(ws, yaml.safe_dump(data))
    held = ws.stage("ligand_placement_assessment") / "assessment.json"
    held.write_text("{}")
    (ws.root / "receptor.pdb").write_text(_ligand_pdb())
    artifacts = {"placement_assessment": ArtifactRef.from_path(held, "measurement_data",
                                                               root=ws.root),
                 "receptor": ArtifactRef.from_path(ws.root / "receptor.pdb", "structure",
                                                   root=ws.root)}

    artifacts = {role: a for role, a in artifacts.items() if moved.get(role) != "absent"}
    out = compile_spec(ws_ctx, spec, systems, archived, artifacts)

    plan, issues = preview_spec(ws_ctx, spec)
    assert not issues
    sequence = [*PREPARED, *(f"release_{i + 1}" for i in range(releases))]
    assert [row["stage"] for row in plan] == [f"{c}_{s}" for c in systems for s in sequence]
    assert all(row["core_h"] is None and row["basis"] for row in plan if row["gpus"])
    protocol = SimulationSpec.model_validate({
        "system": {"files": out.protocol.get("system_files", [])},
        "stages": out.protocol.get("stages", [])})
    assert {s.name: s.gpus for s in protocol.stages if s.gpus} == {
        name: 1 if name.endswith("_refine") else 2 for name in stages
        if name.endswith("_refine") or "_release_" in name}
    keys = {lock["target"]: lock["keys"] for lock in out.mandate.get("locks", [])}
    refined = {"density-guided-simulation-active": "yes",
               "density-guided-simulation-group": "LIG",
               "density-guided-simulation-reference-density-filename": "half_1.mrc",
               "density-guided-simulation-force-constant": 1000.0,
               "density-guided-simulation-adaptive-force-scaling": "no",
               "density-guided-simulation-shift-vector": "-0.2 -0.3 -0.4"}
    assert (spec_problems(spec, ws_ctx), [p.split(": ")[0] for p in out.problems]) == (
        [], problems)
    assert [s.name for s in protocol.stages] == stages
    assert keys == {name: refined if name.endswith("_refine") else {
        "density-guided-simulation-active": "no", "gen-vel": "yes",
        "gen-seed": int(name.rsplit("_", 1)[1]), "continuation": "no"}
        for name in stages if name.endswith(("_refine", "_release_1", "_release_2"))}
    # the approval pins the spec revision, so its evaluation block, beside the inputs
    assert set(out.mandate.get("system_files", [])) == ({
        archived, *data["design"]["candidates"].values(), *filter(None, (
            "maps/half_1.mrc", reserved)), *(a.path for a in artifacts.values()),
        *(path for c in candidates[1:] for path in systems.get(c, {}).values()),
        # every candidate's scored atoms, bound before approval
        *(ws.relpath(ws.stage(BINDINGS) / f"{c}.json") for c in systems)}
        if not problems else set())
    assert [f["path"] for f in out.protocol.get("system_files", [])][:1] == (
        ["receptor.pdb"] if stopped else [systems[candidates[0]]["structure"]]
        if not problems else [])
    assert ("workflow" in out.protocol) == bool(stages)
    assert out.mandate.get("questions", []) == (
        [] if regime else [ligand_placement.spec.BLOCKS["design.regime"][1]])
    if stopped:  # the receptor and no stage, approved at no engine cost once the regime is set
        from myrmidon.core import mandate as mandates
        from myrmidon.orchestration.mandate import MandateStatement, write_mandate
        from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol

        assert write_study_protocol(ws_ctx, ProtocolStatement.model_validate(out.protocol)).ok
        assert write_mandate(ws_ctx, MandateStatement.model_validate(out.mandate)).ok
        shown = mandates.view(ws, mandates.read_mandate(ws))
        assert (shown["status"], shown["estimate_core_h"]) == (
            "ready" if regime else "needs_input", 0.0)
    if regime in ("R3", "R4"):  # site evidence from the assessment record the mandate pins
        from myrmidon.core.artifacts import sha256_file
        from myrmidon.core.mandate import Mandate, Pin
        from myrmidon.core.provenance import ProvenanceEvent
        from myrmidon.workflows.ligand_placement import assessment
        from myrmidon.workflows.ligand_placement.evidence import _site_only, receptor_source

        graph, source = assessment.chemistry(ws, SMILES, None)
        order = {c: assessment.heavy_order(graph, source, *assessment.ligand_atoms(
            ws.root / "in" / f"{c}.pdb")[:3]) for c in candidates}
        held.write_text(json.dumps({
            "resolution": {"a": 1.0, "basis": assessment.RESOLUTION_BASIS["nyquist"]},
            "mask": {"padding_nm": spec.site.mask_padding_nm},
            "receptor_source": receptor_source(ws, spec),
            "maps": {"work": {"sha256": sha256_file(ws.root / "maps/half_1.mrc")}},
            "chemistry": {"source": f"smiles {SMILES}", "order": order},
            "mask_sha256": assessment.mask_sha256(assessment.site_atoms(
                ws, data["design"]["candidates"], order)),
            "scores": {c: {"correlation": 0.5} for c in candidates}}))
        written = ArtifactRef.from_path(held, "measurement_data", root=ws.root)
        ws.ledger.append(ProvenanceEvent(tool="ligand_placement_assessment", outputs=[written]))
        mandates.write_mandate(ws, Mandate(question="q", system_pins=[
            Pin(path="maps/half_1.mrc", sha256=""),
            Pin(path=written.path, sha256=written.sha256)]))
        reported = _site_only(ws, spec)[1]["site_support"]["candidates"]
        held.write_text(held.read_text().replace("0.5", "0.9"))
        edited = _site_only(ws, spec)[1]["site_support"]["candidates"]
        assert ({c: r["mean"] for c, r in reported.items()},
                {c: r["mean"] for c, r in edited.items()}) == (
            dict.fromkeys(candidates, 0.5), dict.fromkeys(candidates))


# (the regime, sections omitted, other fields stated, the fields named). A regime that
# simulates candidates needs its sections and a pressure. No regime takes QM/MM settings.
@pytest.mark.parametrize("regime,omitted,extra,named", [
    ("R1", ["releases"], {}, ["releases"]),
    ("R2", ["refinement", "system.conditions.pressure_bar"], {},
     ["system.conditions.pressure_bar", "refinement"]),
    ("R4", ["refinement", "releases", "system.conditions.pressure_bar"], {}, []),
    (None, ["system.conditions.pressure_bar"], {}, []),
    ("R1", [], {"method": None}, ["method"]),
    ("R1", [], {"sampling": None}, ["sampling"])])
def test_a_simulating_regime_needs_its_sections_before_the_build(regime, omitted, extra, named):
    from myrmidon.core.study_spec import spec_errors
    from myrmidon.workflows import ligand_placement

    data = yaml.safe_load((Path(ligand_placement.__file__).parent / "specs"
                           / "ligand_placement.yaml").read_text())
    data["design"]["regime"] = regime
    for path in omitted:
        *parents, last = path.split(".")
        held = data
        for part in parents:
            held = held[part]
        del held[last]
    data.update(extra)
    found = spec_errors(data) or ligand_placement.problems(
        ligand_placement.SPEC.model_validate(data))
    assert [p.split(": ")[0] for p in found] == named


ASSESSED = ["structure_select", "ligand_placement_assessment"]


# (the regime, the recorded steps the build runs, in order): the assessment comes before
# any parametrisation or solvation, and a regime undecided or site-only runs neither
@pytest.mark.parametrize("regime,steps", [
    ("R3", ASSESSED), ("R4", ASSESSED), (None, ASSESSED),
    ("R1", [*ASSESSED, "ligand_parametrize", "system_build", "system_build"])])
def test_the_assessment_precedes_the_build_and_a_site_only_regime_builds_nothing(
        ws_ctx, regime, steps):
    from types import SimpleNamespace

    from myrmidon.core.study_spec import spec_model
    from myrmidon.workflows import ligand_placement
    from myrmidon.workflows.ligand_placement.compile import build

    data = yaml.safe_load((Path(ligand_placement.__file__).parent / "specs"
                           / "ligand_placement.yaml").read_text())
    data["design"]["regime"] = regime
    (ws_ctx.workspace.root / "inputs").mkdir()
    (ws_ctx.workspace.root / data["maps"]["reserved"]).write_bytes(b"a map")
    ran = []

    def step(run, request, field):
        ran.append(run.step.name)
        return [SimpleNamespace(role=role, path=f"{run.step.name}/{role}") for role in (
            "structure", "topology", "index", "itp", "measurement_data")]

    built = build(ws_ctx, spec_model(data).model_validate(data), "inputs/receptor.pdb", step)
    assert (ran, sorted(built.systems), sorted(built.artifacts)) == (
        steps, sorted(data["design"]["candidates"]) if regime == "R1" else [],
        ["placement_assessment", "receptor"])


#: a ligand of five distinct heavy atoms and one of two equivalent oxygens on one carbon
#: (Å, about the middle of the test map)
ASYMMETRIC = [("C", (10.0, 10.0, 9.0)), ("N", (11.4, 10.2, 9.0)), ("O", (12.1, 11.4, 9.1)),
              ("S", (9.2, 11.3, 9.4)), ("C", (8.0, 10.6, 10.1))]
CARBOXYLATE = [("C", (10.0, 10.0, 9.0)), ("C", (11.5, 10.0, 9.0)), ("O", (12.2, 11.1, 9.0)),
               ("O", (12.2, 8.9, 9.0))]


def _fitted_as_given(calls: list):
    """A stand-in for ChimeraX that saves each placement where it was given, recording
    each command of the script with the placement's name in place of its files."""
    from myrmidon.engines.process import Completed

    def run(name, argv, cwd, stdin, env, timeout):
        source = None
        for line in Path(argv[-1]).read_text().splitlines():
            word, *rest = line.split()
            if word == "open" and rest[0].endswith(".pdb"):
                source = Path(rest[0])
            if word == "save":
                Path(rest[0]).write_text(source.read_text())
            calls.append((name, line.replace(str(source), "{source}").replace(
                str(Path(rest[0]) if word == "save" else source), "{placed}")
                if source else line))
        return Completed(args=argv, returncode=0)

    return run


# (the ligand, whether flips are decoys, the decoys dropped as duplicates of a placement
# kept before them). Candidate b is a flipped about its long axis: a's flip about that axis
# is b, a 180° rotation is its axis's flip, b's flips and rotations are a's. The
# carboxylate's flip is itself, so b is a, every decoy of b one of a's, and a quarter turn
# about its symmetry axis either way is one placement
DECOYS = [
    (ASYMMETRIC, "ONCSC", True, [
        "a_flip1", *(f"a_rot180_{k}{side}" for k in (1, 2, 3) for side in "pm"),
        "b_flip1", "b_flip2", "b_flip3", "b_rot90_1p", "b_rot90_1m",
        *(f"b_rot180_{k}{side}" for k in (1, 2, 3) for side in "pm")]),
    (CARBOXYLATE, "CC(=O)[O-]", False, [
        "a_rot90_1m", "a_rot180_1p", "a_rot180_1m", "a_rot180_2m", "a_rot180_3p",
        "a_rot180_3m", *(f"b_{move}_{k}{side}" for move in ("rot90", "rot180", "shift0.2")
                         for k in (1, 2, 3) for side in "pm")]),
]


@pytest.mark.parametrize("ligand,smiles,flips,dropped", DECOYS)
def test_rigid_decoys_are_symmetry_distinct_and_placed_by_the_candidates_procedure(
        ws_ctx, ligand, smiles, flips, dropped):
    import json

    import numpy as np
    from scipy.spatial.transform import Rotation
    from tests.unit.analysis.test_poses import write_map

    from myrmidon.core.study_spec import spec_model
    from myrmidon.orchestration.spec import spec_problems
    from myrmidon.workflows import ligand_placement
    from myrmidon.workflows.ligand_placement import assessment, scoring
    from myrmidon.workflows.ligand_placement import spec as placement
    from myrmidon_study.poses import heavy_atom_graph, symmetric_rmsd

    # nothing undecided stops the build, the assessment or the rigid placement
    template = yaml.safe_load((Path(ligand_placement.__file__).parent / "specs"
                               / "ligand_placement.yaml").read_text())
    held = spec_model(template).model_validate(template)
    assert ([p for p in spec_problems(held) if "undecided" in p],
            {at: placement.undecided(held, at) for at in ("build", "approval", "overlay")}) == (
        [], {"build": [], "approval": ["design.regime", "refinement.force_constant",
                                       "evaluation.criterion"],
             "overlay": ["figures.contour"]})

    ws, calls = ws_ctx.workspace, []
    ws_ctx.process = _fitted_as_given(calls)
    elements = [e for e, _ in ligand]
    a = np.array([at for _, at in ligand])
    b = Rotation.from_rotvec(np.pi * np.linalg.eigh(np.cov((a - a.mean(0)).T))[1][:, -1]
                             ).apply(a - a.mean(0)) + a.mean(0)  # a's flip about its long axis
    (ws.root / "in").mkdir()
    for name, xyz in (("a", a), ("b", b), ("receptor", a[:1] + 6.0)):
        assessment._write_pdb(ws.root / "in" / f"{name}.pdb", elements[:len(xyz)], xyz)
    for half, noise in (("half_1", 0.02), ("half_2", 0.05)):
        write_map(ws.root / "in" / f"{half}.mrc", list(a), noise=noise)
    request = assessment.AssessmentRequest(
        receptor="in/receptor.pdb", candidates={"a": "in/a.pdb", "b": "in/b.pdb"},
        work_map="in/half_1.mrc", reserved_sha256="r" * 64, resolution_a="nyquist",
        receptor_source="in/receptor.pdb", smiles=smiles,
        mask_padding_nm=0.3,
        rotations_deg=[90, 180], flips=flips, translations_nm=[0.2], cluster_rmsd_nm=0.05)
    ws.restrict_access(("in/half_2.mrc",), blinded=False)
    ws.resolve("in/alias.mrc").symlink_to(ws.resolve("in/half_2.mrc"))
    blocked = assessment.assess(ws_ctx, request.model_copy(update={"work_map": "in/alias.mrc"}))
    assert not list(ws.root.rglob("assessment.json"))
    assert blocked.error.code == "FILE_SEALED"
    observed = assessment.assess(ws_ctx, request)
    assert observed.ok, observed.summary
    record = json.loads((ws.root / observed.artifacts[0].path).read_text())
    mol = heavy_atom_graph(elements, a)
    kept = {name: np.array(assessment._atoms(ws.root / "in" / f"{name}.pdb")[1])
            for name in ("a", "b")}
    kept |= {name: assessment._atoms(ws.root / record["placement"]["fitted"][name]["path"])[1]
             for name in record["decoys"]["of"]}
    closest = min(symmetric_rmsd(mol, kept[name], y)[0] for name in record["decoys"]["of"]
                  for other, y in kept.items() if other != name)
    scores = {name: s["correlation"] for name, s in record["scores"].items()}
    assert record["decoys"]["dropped"] == dropped
    assert closest >= 0.5  # every decoy kept is apart from every other placement
    # one script, the same commands for every candidate and decoy
    assert {line for _, line in calls if "{source}" in line or "{placed}" in line
            or line.startswith(("fitmap", "close"))} == set(assessment.FITMAP)
    assert sum(line.startswith("fitmap") for _, line in calls) == len(scores)
    assert max(scores, key=scores.get) == "a" and record["maps"]["reserved"] == {
        "sha256": "r" * 64}
    # the reserved map is registered by its hash alone: no byte of it is an input of the step
    assessed = next(e for e in ws.ledger.events() if e.tool == "ligand_placement_assessment")
    assert not any("half_2" in a.path for a in assessed.inputs)
    assert record["resolution"] == {"a": 2 * 0.5,
                                    "basis": assessment.RESOLUTION_BASIS["nyquist"]}
    # assessed again after a setting changed (a draft's), the record the mandate pins is
    # the one scoring reads, its file untouched
    from myrmidon.core.mandate import Mandate, Pin, write_mandate

    again = assessment.assess(ws_ctx, request.model_copy(update={"mask_padding_nm": 0.4}))
    write_mandate(ws, Mandate(question="q", system_pins=[Pin(
        path=observed.artifacts[0].path, sha256=observed.artifacts[0].sha256)]))
    assert again.ok and scoring.assessed(ws)["mask"]["padding_nm"] == 0.3
    # every file the assessment read is its input: a candidate edited at its path is not
    # served the assessment of the file it replaced
    from myrmidon.orchestration.spec import _reused

    stated = request.model_copy(update={"mask_padding_nm": 0.4}).model_dump(mode="json")
    reused = _reused(ws, "ligand_placement_assessment", stated)
    (ws.root / "in" / "b.pdb").write_text((ws.root / "in" / "a.pdb").read_text())
    assert (reused is not None, _reused(ws, "ligand_placement_assessment", stated)) == (
        True, None)


# (a ligand file's atom names, the element column it states or none, the declared
# molecule's elements by name): each atom's element from its column, else the declared
# atom of its name, else read from its name with two-letter elements kept
ELEMENTS = [
    (["C1", "CL1", "BR1", "O1"], None, {}, ["C", "Cl", "Br", "O"]),
    (["C1", "C2"], ["C", "Cl"], {}, ["C", "Cl"]),
    (["C1", "C2"], None, {"C2": "Cl"}, ["C", "Cl"]),
]


@pytest.mark.parametrize("names,column,declared,elements", ELEMENTS)
def test_a_ligand_files_elements_come_from_its_column_the_declared_molecule_or_its_names(
        tmp_path, names, column, declared, elements):
    from myrmidon.workflows.ligand_placement import assessment

    path = tmp_path / "ligand.pdb"
    path.write_text("".join(
        f"HETATM{n:5d} {name:<4} LIG A   1    {n:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00"
        f"          {(column or [''] * len(names))[n - 1]:>2}\n"
        for n, name in enumerate(names, 1)) + "END\n")
    assert assessment.ligand_atoms(path, declared)[1] == elements


def _fitted_by(rotation, shift, onto: dict[str, str]):
    """A stand-in for ChimeraX that moves each placement it is given by ``rotation`` and
    ``shift`` (Å), but lays each placement named in ``onto`` on another's given atoms."""
    from myrmidon.engines.process import Completed
    from myrmidon.workflows.ligand_placement import assessment

    def run(name, argv, cwd, stdin, env, timeout):
        source = None
        for line in Path(argv[-1]).read_text().splitlines():
            word, *rest = line.split()
            if word == "open" and rest[0].endswith(".pdb"):
                source = Path(rest[0])
            if word == "save":
                laid = source.with_name(f"{onto.get(source.stem, source.stem)}.pdb")
                names, elements, xyz, resnames = assessment.ligand_atoms(laid)
                assessment._write_pdb(Path(rest[0]), elements, rotation.apply(xyz) + shift,
                                      names, resnames)
        return Completed(args=argv, returncode=0)

    return run


def test_rigid_placement_preserves_atom_identity_and_counts_collapsed_decoys(ws_ctx):
    """Two candidates of one ligand, the second's atoms in reverse order under another
    residue name, each with a hydrogen; ChimeraX moves every placement by one known rigid
    motion but lays two of the first candidate's decoys on it. Each fitted file keeps its
    own atoms' names, order and residue name, its hydrogen carried by the motion fitted on
    the heavy atoms; the two decoys stay named and count with their candidate as one."""
    import json

    import numpy as np
    from scipy.spatial.transform import Rotation
    from tests.unit.analysis.test_poses import write_map

    from myrmidon.workflows.ligand_placement import assessment

    ws = ws_ctx.workspace
    rotation, shift = Rotation.from_euler("xyz", [20, -35, 50], degrees=True), \
        np.array([0.7, -0.4, 0.3])
    ws_ctx.process = _fitted_by(rotation, shift, {"a_rot180_1p": "a", "a_rot180_2p": "a"})
    names = ["C1", "N1", "O1", "S1", "C2", "H1"]
    elements = [n[0] for n in names]
    a = np.array([at for _, at in ASYMMETRIC] + [(12.6, 12.0, 9.1)])
    b = a[::-1] + (0.0, 0.0, 1.5)
    (ws.root / "in").mkdir()
    assessment._write_pdb(ws.root / "in" / "a.pdb", elements, a, names, ["LIG"] * 6)
    assessment._write_pdb(ws.root / "in" / "b.pdb", elements[::-1], b, names[::-1],
                          ["UNK"] * 6)
    assessment._write_pdb(ws.root / "in" / "receptor.pdb", ["C"], a[:1] + 6.0)
    write_map(ws.root / "in" / "half_1.mrc", list(a[:5]), noise=0.02)
    observed = assessment.assess(ws_ctx, assessment.AssessmentRequest(
        receptor="in/receptor.pdb", candidates={"b": "in/b.pdb", "a": "in/a.pdb"},
        work_map="in/half_1.mrc", resolution_a="nyquist", receptor_source="in/receptor.pdb",
        smiles="ONCSC", mask_padding_nm=0.3, rotations_deg=[180], flips=False,
        translations_nm=[], cluster_rmsd_nm=0.05))
    assert observed.ok, observed.summary
    record = json.loads((ws.root / observed.artifacts[0].path).read_text())
    fitted = record["placement"]["fitted"]
    for name, given in (("a", a), ("b", b)):
        held = assessment.ligand_atoms(ws.root / fitted[name]["path"])
        source = assessment.ligand_atoms(ws.root / "in" / f"{name}.pdb")
        assert (held[0], held[1], held[3]) == (source[0], source[1], source[3])
        assert np.abs(held[2] - (rotation.apply(given) + shift)).max() < 2e-3
    laid = {name for group in record["after_fit"]["groups"] if "a" in group for name in group}
    assert (laid, record["after_fit"]["candidate_collisions"], record["chemistry"]["order"]) == (
        {"a", "a_rot180_1p", "a_rot180_2p"}, [], {"a": [2, 1, 0, 3, 4], "b": [3, 4, 5, 2, 1]})
    assert {"a_rot180_1p", "a_rot180_2p"} <= set(record["decoys"]["of"])


@pytest.mark.chimerax
def test_chimerax_fits_a_displaced_placement_back_onto_its_density(ws_ctx):
    import numpy as np
    from tests.unit.analysis.test_poses import write_map

    from myrmidon.config import MyrmidonConfig
    from myrmidon.engines import discovery
    from myrmidon.workflows.ligand_placement import assessment

    found = discovery.find_chimerax(MyrmidonConfig.load())
    if not found.available:
        pytest.skip(f"ChimeraX is not runnable here: {found.hint}")
    ws_ctx.process, ws_ctx.config.chimerax_bin = None, found.path
    a = np.array([at for _, at in ASYMMETRIC])
    work = write_map(ws_ctx.workspace.root / "work.mrc", list(a))
    elements = [e for e, _ in ASYMMETRIC]
    placed, _ = assessment.rigid_placement(
        ws_ctx, ws_ctx.workspace.stage("placement"), work,
        {"moved": ([f"{e}{n}" for n, e in enumerate(elements, 1)], elements,
                   a + (0.8, -0.6, 0.4), ["LIG"] * len(a), list(range(len(a))))})
    assert np.abs(placed["moved"]["positions"] - a).max() < 0.3


A = ([0.62, 0.63, 0.61], [0.62, 0.64, 0.63])
B = ([0.50, 0.52, 0.51], [0.49, 0.51, 0.50])
HALVES = ([0.50, 0.75], [0.50, 0.75])
# (each candidate's scores over the scored window of each release, None for a failed release
# and None in a window for an unavailable frame; the reserved map: held out, opened before
# the freeze, or absent; the regime; the stated criterion; the comparison's status and score
# kind; each pair on the map site support reads as (left, right, left - right, both ranges);
# the criterion's result per pair; each candidate's range of release means)
ORIENTATION = [
    ({"a": A, "b": B}, "held_out", "R1", "gap_exceeds_both_ranges", "complete", "held_out",
     [("a", "b", 0.12, 0.03, 0.03)], [True], {"a": 0.01, "b": 0.01}),
    ({"a": ([0.60, 0.58, 0.62], [0.57, 0.61, 0.59]),
      "b": ([0.58, 0.60, 0.56], [0.59, 0.57, 0.61])}, "held_out", "R2",
     "gap_exceeds_both_ranges", "complete", "held_out", [("a", "b", 0.01, 0.05, 0.05)],
     [False], {"a": 0.01, "b": 0.01}),
    ({"a": ([0.51],), "b": ([0.50],)}, "held_out", "R1", None, "complete", "held_out",
     [("a", "b", 0.01, 0.0, 0.0)], None, {"a": None, "b": None}),
    ({"a": HALVES, "b": ([0.25, 0.50], [0.25, 0.50])}, "held_out", "R1",
     "gap_exceeds_both_ranges", "complete", "held_out", [("a", "b", 0.25, 0.25, 0.25)],
     [False], {"a": 0.0, "b": 0.0}),
    ({"a": (A[0], [*A[1], 0.40]), "b": B}, "held_out", "R1", "gap_exceeds_both_ranges",
     "complete", "held_out", [("a", "b", 0.0879, 0.24, 0.03)], [False], {"a": 0.0475, "b": 0.01}),
    ({"c": ([0.5],), "a": ([0.5],), "b": ([0.5],)}, "held_out", "R1", "none", "complete",
     "held_out", [("a", "b", 0.0, 0.0, 0.0), ("a", "c", 0.0, 0.0, 0.0),
                  ("b", "c", 0.0, 0.0, 0.0)], None, {"a": None, "b": None, "c": None}),
    ({"a": A, "b": B}, "absent", "R1", "gap_exceeds_both_ranges", "complete", "in_sample",
     [("a", "b", 0.12, 0.03, 0.03)], [], {"a": 0.01, "b": 0.01}),
    ({"a": A, "b": B}, "breached", "R1", "gap_exceeds_both_ranges", "incomplete",
     "in_sample", [("a", "b", 0.12, 0.03, 0.03)], [], {"a": 0.01, "b": 0.01}),
    ({"a": A, "b": (B[0], None)}, "held_out", "R2", "gap_exceeds_both_ranges", "incomplete",
     "held_out", [("a", "b", None, 0.03, None)], [None], {"a": 0.01, "b": None}),
    ({"a": A, "b": (B[0], [0.49, None, 0.50])}, "held_out", "R2", None, "incomplete",
     "held_out", [("a", "b", None, 0.03, None)], None, {"a": 0.01, "b": None}),
    ({"a": A, "b": B}, "held_out", "R3", "gap_exceeds_both_ranges", "not_attempted",
     "in_sample", [], None, {}),
]
VERDICTS = {"preferred", "set", "discriminated", "winner", "outcome"}


def _keys(value) -> set:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    return {k for v in value for k in _keys(v)} if isinstance(value, list) else set()


@pytest.mark.parametrize(
    "scores,reserved,regime,criterion,status,kind,pairs,gaps,between", ORIENTATION,
    ids=["separated", "overlapping", "one-frame", "equal-gap-and-range", "extreme-frame",
         "three-tied", "work-only", "breached-seal", "failed-competitor", "missing-frame",
         "site-only"])
def test_orientation_reports_measurements_and_optional_arithmetic(
        scores, reserved, regime, criterion, status, kind, pairs, gaps, between):
    from myrmidon.workflows.ligand_placement.evidence import findings

    roles = ("work",) if reserved == "absent" else ("work", "reserved")
    releases = {f"{c}_{n}": {"status": "failed"} if frames is None else {
        "status": "released", "run_id": f"{c}_{n}@1",
        **{role: {"correlation": frames, "frames": list(range(len(frames)))} for role in roles}}
        for c, held in scores.items() for n, frames in enumerate(held, 1)}
    maps = {role: {"path": f"maps/{role}.mrc", "sha256": role[0]} for role in roles}
    found = findings({c: [f"{c}_{n}" for n in range(1, len(h) + 1)] for c, h in scores.items()},
                     releases, frames=0.5, maps=maps, held_out=reserved == "held_out",
                     breached=reserved == "breached", criterion=criterion, regime=regime,
                     site={c: 0.4 for c in scores})
    held = found["orientation_discrimination"]
    judged = held["by_map"].get(found["site_support"]["map"], {"pairs": [], "candidates": {}})
    calculated = held.get("requested_calculation")
    assert (held["status"], held["score_kind"]) == (status, kind)
    assert [(p["left"], p["right"], p["difference"], p["left_range"], p["right_range"])
            for p in judged["pairs"]] == [
        (left, right, None if d is None else pytest.approx(d, abs=1e-4),
         None if lr is None else pytest.approx(lr), None if rr is None else pytest.approx(rr))
        for left, right, d, lr, rr in pairs]
    assert ([p["gap_exceeds_both_ranges"] for p in calculated["pairs"]]
            if calculated else None) == gaps
    assert {c: r["between_release_range"] for c, r in judged["candidates"].items()} == {
        c: None if v is None else pytest.approx(v) for c, v in between.items()}
    assert not _keys(found) & VERDICTS
    # every release keeps its own measurements, a failed competitor's survivors too
    assert sorted(r["release"] for rows in found["release_persistence"].values()
                  if isinstance(rows, list) for r in rows) == (
        [] if regime == "R3" else sorted(releases))


def _cited(ws, runs, step):
    """One step of a pose screen's ledger: a run, a protocol write naming the reserved map
    among its inputs, the workflow's scores of a release's latest run on it (or of a run
    superseded since), a script's own per-frame scores citing it (``measure``), a script's
    measurement citing it refused, or a script it is an input of: declared by the script
    (``input``, spelled ``./maps/half_2.mrc``), its bytes under another path (``copy``), or
    handed by the study context (``handed``); or the assessment, which registers it by its
    hash alone (``assess``)."""
    import hashlib
    import json

    from tests.unit.orchestration.test_report import _ran

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.validation import Finding

    act, _, stage = step.partition(":")
    reserved = ["./maps/half_2.mrc"]
    if act == "run":
        runs[stage] = _ran(ws, stage)
        return
    if act == "copy":
        (ws.root / "maps").mkdir(exist_ok=True)
        (ws.root / "maps/half_2.mrc").write_bytes(b"half-map")
    outputs = []
    submission = runs.get(stage, f"{stage}@old").partition("@")[2]
    if act == "tamper":  # a score file's bytes changed after the ledger recorded them
        held = ws.stage("scores") / f"{stage}_reserved_{submission}.json"
        held.write_text(held.read_text().replace("0.8", "0.9"))
        return
    if act == "score":
        scored = ws.stage("scores") / f"{stage}_reserved_{submission}.json"
        scored.write_text(json.dumps({"release": stage, "role": "reserved", "correlation": [0.8],
                                      "run_id": runs.get(stage, f"{stage}@old")}))
        outputs = [ArtifactRef.from_path(scored, "measurement_data", root=ws.root)]
    declared = {"input": ("./maps/half_2.mrc", "input", "0" * 64),
                "copy": ("scratch/half.mrc", "input", hashlib.sha256(b"half-map").hexdigest()),
                "handed": ("maps/half_2.mrc", "density_map", "0" * 64),
                "write": ("maps/half_2.mrc", "input", "0" * 64),
                "score": ("maps/half_2.mrc", "density_map", "0" * 64),
                "assess": ("maps/half_1.mrc", "density_map", "1" * 64)}.get(act)
    ws.ledger.append(ProvenanceEvent(
        tool={"write": "protocol_write", "assess": "ligand_placement_assessment",
              "score": "ligand_placement_scores"}.get(act, "script_run"),
        params={"reserved_sha256": "0" * 64} if act == "assess" else
        {"release": stage, "role": "reserved"} if act == "score" else {},
        inputs=[ArtifactRef(path=declared[0], role=declared[1], sha256=declared[2],
                            size_bytes=1)] if declared else [], outputs=outputs,
        measured={"measurements": [{
            "name": "pose_frame_scores", "stage": stage, "statistics": {"frame_0": 0.8},
            "sources": reserved, "context": {"run_id": runs.get(stage, f"{stage}@old")}}]}
        if act == "measure" else {},
        findings=[Finding(id="SCRIPT_NOT_OF_THIS_STUDY", message="not kept",
                          details={"sources": reserved})] if act == "refused" else []))


EVERY_RUN = ["run:A_on", "run:A_off1", "run:B_on", "run:B_off1"]
BEFORE_B = ["run:A_on", "run:A_off1"]
# (the ledger's steps; whether every candidate stands at a terminal status, whether the
# reserved map was first cited after they did, A's reserved per-frame scores): a score, or a
# script handed the map, after every run is held out, whatever protocol naming the map is
# written before or after, an assessment registering its hash before; a script's own
# scores, or a score file changed since (its run still scored once), are read by no
# finding; a stage run again
# after a score or after a script received the map, or a refused citation or a script's own
# input naming the map or holding its bytes before the last run, unseals it; a score of a
# run since superseded is none; a stage not run leaves nothing settled
POSE_LEDGERS = [
    ([*EVERY_RUN, "score:A_off1"], True, True, [0.8]),
    (["assess", *EVERY_RUN, "score:A_off1"], True, True, [0.8]),
    ([*EVERY_RUN, "score:A_off1", "tamper:A_off1"], True, True, None),
    ([*EVERY_RUN, "measure:A_off1"], True, True, None),
    ([*EVERY_RUN, "score:A_off1", "write"], True, True, [0.8]),
    ([*BEFORE_B, "write", "run:B_on", "run:B_off1", "score:A_off1"], True, True, [0.8]),
    ([*EVERY_RUN, "score:A_off1", "run:B_off1"], True, False, [0.8]),
    ([*BEFORE_B, "refused", "run:B_on", "run:B_off1", "score:A_off1"], True, False, [0.8]),
    ([*BEFORE_B, "input", "run:B_on", "run:B_off1", "score:A_off1"], True, False, [0.8]),
    ([*BEFORE_B, "copy", "run:B_on", "run:B_off1", "score:A_off1"], True, False, [0.8]),
    ([*EVERY_RUN, "handed", "score:A_off1"], True, True, [0.8]),
    ([*EVERY_RUN, "handed", "run:B_off1", "score:A_off1"], True, False, [0.8]),
    ([*EVERY_RUN, "score:A_off1", "run:A_off1"], True, False, None),
    (EVERY_RUN[:3], False, False, None),
]


@pytest.mark.parametrize(("steps", "settled", "sealed", "scores"), POSE_LEDGERS)
def test_a_ligand_placement_reads_the_reserved_map_as_cited_after_every_candidate_settled(
        ws_ctx, steps, settled, sealed, scores):
    from tests.unit.orchestration.test_report import _screen

    from myrmidon.workflows.ligand_placement.evidence import evidence
    from myrmidon.workflows.ligand_placement.scoring import scored_runs

    ws, runs = ws_ctx.workspace, {}
    for step in steps:
        _cited(ws, runs, step)
    held = evidence(ws, _screen(releases=1), ws.ledger.events())
    frozen, opened = held["frozen_at"], held["reserved_opened_at"]
    assert (frozen is not None, frozen is not None and opened is not None and opened > frozen,
            (held["releases"]["A_off1"]["reserved"] or {}).get("correlation")) == (
        settled, sealed, scores)
    # a run the ledger shows scored is never scored again, whatever its file holds now
    since = len(steps) - (steps[::-1].index("run:A_off1") if "run:A_off1" in steps
                          else len(steps))
    assert (("A_off1", "reserved", runs.get("A_off1", "@").partition("@")[2])
            in scored_runs(ws, ws.ledger.events())) == ("score:A_off1" in steps[since:])


def _placement_spec(**fields):
    """The template with its undecided fields settled, the ligand ``SMILES`` and ``fields``
    (dotted paths) set."""
    from myrmidon.core.study_spec import spec_model
    from myrmidon.workflows import ligand_placement

    data = yaml.safe_load((Path(ligand_placement.__file__).parent / "specs"
                           / "ligand_placement.yaml").read_text())
    for path, value in {**DECIDED, "system.states.LIG.smiles": SMILES, **fields}.items():
        _set(data, path, value)
    return spec_model(data).model_validate(data)


#: a pocket of four atoms off one plane, and a carboxyl's heavy atoms beside it (Å)
POCKET = [(10.0, 10.0, 10.0), (12.0, 10.0, 10.0), (10.0, 12.0, 10.0), (10.0, 10.0, 12.0)]
HEAVY = [xyz for name, xyz in LIGAND if name in ("C1", "O1", "O2")]


def _frame(how: str) -> list:
    """The pocket and ligand of one release frame: moved together or the ligand alone by
    1 Å, the ligand's two oxygens in each other's places, or the pocket collapsed onto one
    line."""
    pocket, ligand = np.array(POCKET), np.array(HEAVY)
    if how in ("together", "unaligned"):
        pocket, ligand = pocket + (1, 0, 0), ligand + (1, 0, 0)
    if how == "ligand":
        ligand = ligand + (0, 1, 0)
    if how == "swapped":
        ligand = ligand[[0, 2, 1]]
    if how == "degenerate":
        pocket = np.array([(10.0 + k, 10.0, 10.0) for k in range(4)])
    return np.vstack([pocket, ligand])


# (how the frame differs from the end of refinement; the pocket-relative RMSD, the
# displacement in the maps' frame (Å), the mapping, why the RMSD is unavailable)
MOTIONS = [
    ("together", 0.0, 1.0, [0, 1, 2], None),
    ("ligand", 1.0, 1.0, [0, 1, 2], None),
    ("swapped", 0.0, 0.0, [0, 2, 1], None),
    ("unaligned", None, 1.0, None, "alignment_atoms_unspecified"),
    ("degenerate", None, 0.0, None, "pocket_degenerate"),
]


@pytest.mark.parametrize("how,pocket,shown,mapping,reason", MOTIONS)
def test_release_geometry_separates_pocket_and_map_motion(how, pocket, shown, mapping, reason):
    from myrmidon.workflows.ligand_placement.measures import Binding, release_geometry
    from myrmidon_study.poses import heavy_atom_graph

    binding = Binding(receptor=[0, 1, 2, 3], components={}, ligand=[4, 5, 6],
                      elements=["C", "O", "O"], pairs={},
                      alignment=None if how == "unaligned" else [0, 1, 2, 3])
    reference = np.vstack([POCKET, HEAVY])
    held = release_geometry(heavy_atom_graph(["C", "O", "O"], HEAVY), binding,
                            (reference, None), [(_frame(how), None)], (1.0, 2.0, 3.0), {})
    assert (None if held["pocket_rmsd_a"][0] is None else
            pytest.approx(held["pocket_rmsd_a"][0], abs=1e-4)) == pocket
    assert held["map_displacement_a"][0] == pytest.approx(shown, abs=1e-4)
    assert held["mapping"][0] == mapping
    assert [u["reason"] for u in held["unavailable"]] == ([reason] if reason else [])
    # an unavailable frame counts as no valid frame, never as a zero
    assert held["summary"]["pocket_rmsd_a"]["valid"] == (0 if reason else 1)


# (how the ligand lies across the periodic box in the frame): as at the end of refinement,
# moved whole by one box vector, or with one atom wrapped apart from the others
WRAPS = ["none", "molecule", "atom"]


@pytest.mark.parametrize("wrap", WRAPS)
def test_release_contacts_preserve_coverage_and_periodicity(wrap):
    from myrmidon.workflows.ligand_placement.measures import Binding, release_geometry, summary
    from myrmidon_study.poses import heavy_atom_graph

    box = np.array([30.0, 30.0, 30.0, 90.0, 90.0, 90.0])
    reference = np.vstack([POCKET, HEAVY]) - (9.0, 0, 0)  # the ligand near the cell's face
    frame = reference.copy()
    if wrap == "molecule":
        frame[4:] += (-30.0, 0, 0)
    if wrap == "atom":
        frame[5] += (-30.0, 0, 0)
    binding = Binding(receptor=[0, 1, 2, 3], components={}, ligand=[4, 5, 6],
                      elements=["C", "O", "O"], pairs={"polar": {"oxygen": (5, 1)}},
                      alignment=[0, 1, 2, 3])
    held = release_geometry(heavy_atom_graph(["C", "O", "O"], HEAVY), binding,
                            (reference, box), [(frame, box)], (0, 0, 0), {"polar": 3.5})
    assert held["pocket_rmsd_a"][0] == pytest.approx(0.0, abs=1e-4)
    assert held["pairs"]["polar"]["oxygen"]["distance_a"][0] == pytest.approx(
        float(np.linalg.norm(reference[5] - reference[1])), abs=1e-4)
    # distances of 3, 3.5 and 4 Å and a missing frame against a 3.5 Å cutoff
    assert {k: v for k, v in summary([3.0, 3.5, 4.0, None], 3.5).items()
            if k in ("hits", "valid", "total", "occupancy", "coverage")} == {
        "hits": 2, "valid": 3, "total": 4, "occupancy": pytest.approx(2 / 3),
        "coverage": "partial"}
    assert summary([None], 3.5)["occupancy"] is None


#: the selected receptor: a residue, a kept zinc and a kept water, chain A
RECEPTOR = [("ALA", 1, "N", (10.0, 10.0, 10.0), "N"), ("ALA", 1, "CA", (11.4, 10.0, 10.0), "C"),
            ("ALA", 1, "C", (12.0, 11.4, 10.0), "C"), ("ALA", 1, "O", (13.2, 11.6, 10.0), "O"),
            ("ALA", 1, "CB", (11.9, 9.2, 11.2), "C"), ("ZN", 2, "ZN", (14.0, 8.0, 10.0), "ZN"),
            ("HOH", 3, "O", (8.0, 12.0, 10.0), "O")]
#: the built system: the residue with hydrogens in the force field's order and the terminal
#: oxygen the build adds, the zinc, the kept water, the ligand, then bulk water and an ion
BUILT = [("1ALA", "N"), ("1ALA", "H"), ("1ALA", "CA"), ("1ALA", "HA"), ("1ALA", "CB"),
         ("1ALA", "HB1"), ("1ALA", "C"), ("1ALA", "O"), ("1ALA", "OXT"), ("2ZN", "ZN"),
         ("3SOL", "OW"), ("3SOL", "HW1"), ("3SOL", "HW2"), *(("4LIG", n) for n, _ in LIGAND),
         ("5SOL", "OW"), ("5SOL", "HW1"), ("5SOL", "HW2"), ("6NA", "NA")]
# (the run inputs of a release's segments, what each states; its status): density off and
# no restraint on every segment with fresh velocities from its seed on the first, a density
# force or a restraint on the second segment, another seed, a segment that states nothing
SEGMENTS = [
    ([{"velocities": {"generated": True, "seed": 2}}, {}], "released"),
    ([{"velocities": {"generated": True, "seed": 2}}, {"density_guided": True}], "held"),
    ([{"velocities": {"generated": True, "seed": 2}}, {"restrained_atoms": 4}], "held"),
    ([{"velocities": {"generated": True, "seed": 7}}, {}], "seed_differs"),
    ([{"velocities": {"generated": False, "seed": 2}}, {}], "seed_differs"),
    ([{"velocities": {"generated": True, "seed": 2}}, None], "unverified"),
]


@pytest.mark.parametrize("segments,status", SEGMENTS)
def test_scoring_preserves_receptor_membership_and_segment_identity(ws_ctx, segments, status):
    from myrmidon.workflows.ligand_placement import assessment
    from myrmidon.workflows.ligand_placement.measures import (
        bind,
        geometry_sha256,
        kept_frames,
        release_status,
    )

    ws = ws_ctx.workspace
    (ws.root / "receptor.pdb").write_text("".join(
        f"{'ATOM  ' if resname == 'ALA' else 'HETATM'}{n:5d} {name:<4} {resname:>3} A"
        f"{number:4d}    " + "".join(f"{x:8.3f}" for x in xyz)
        + f"  1.00  0.00          {element:>2}\n"
        for n, (resname, number, name, xyz, element) in enumerate(RECEPTOR, 1)) + "END\n")
    at = {name: xyz for _, _, name, xyz, _ in RECEPTOR}
    ligand = dict(LIGAND)
    rows = [(r, n, ligand.get(n) if r == "4LIG" else at.get(n, (20.0, 20.0, 20.0)))
            for r, n in BUILT]
    (ws.root / "conf.gro").write_text(f"built\n{len(rows):5d}\n" + "".join(
        f"{r[0]:>5}{r[1:]:<5}{name:>5}{k:5d}" + "".join(f"{v / 10:8.3f}" for v in xyz) + "\n"
        for k, (r, name, xyz) in enumerate(rows, 1)) + "   3.00000   3.00000   3.00000\n")
    spec = _placement_spec(**{
        "site.alignment_atoms": ["A:ALA1:N", "A:ALA1:CA", "A:ALA1:CB"],
        "measure": {"polar": {"quantity": "pair_distance", "over": "release",
                              "pairs": {"oxygen": ["LIG:O1", "A:ALA1:O"]},
                              "distance": {"cutoff_angstrom": 3.5}}}})
    binding, problems = bind(ws, spec, "receptor.pdb", "conf.gro")
    assert problems == []
    # the scored receptor: the kept residue's, zinc's and water's heavy atoms, the
    # assessment's receptor's and the terminal oxygen the build added, stated as a fact; no
    # hydrogen, bulk water or ion
    assert binding.receptor == [0, 2, 4, 6, 7, 8, 9, 10]
    assert binding.components == {"polymer": {"N": 1, "C": 3, "O": 2}, "hetero": {"Zn": 1},
                                  "water": {"O": 1}}
    assert binding.differs == [{"residue": "A:ALA1", "added": ["OXT"], "dropped": []}]
    held = assessment.receptor_heavy(*assessment._atoms(ws.root / "receptor.pdb"))[0]
    assert assessment.element_counts(held) == {"C": 3, "N": 1, "O": 2, "Zn": 1}
    # the ligand's heavy atoms in the declared molecule's order (O1, C1, O2, CL1 of SMILES)
    assert (binding.ligand, binding.pairs, binding.alignment) == (
        [14, 13, 15, 16], {"polar": {"oxygen": (14, 7)}}, [0, 2, 4])
    # a label naming no atom of its residue is refused with the atoms it holds
    wrong = _placement_spec(**{"site.alignment_atoms": ["A:ALA1:N", "A:ALA1:CA", "A:ALA1:CG"]})
    assert bind(ws, wrong, "receptor.pdb", "conf.gro")[1][0].startswith(
        "site.alignment_atoms: the built residue of A:ALA1 holds 0 atoms named CG")
    # a resumed run's overlapping restart frame is kept once, as the later segment wrote it
    assert kept_frames([[0.0, 1.0, 2.0, 3.0], [3.0, 4.0]]) == [(0, 0), (0, 1), (0, 2),
                                                                (1, 0), (1, 1)]
    off = {"density_guided": False, "restrained_atoms": 0}
    assert release_status([{**off, **s} if s is not None else {} for s in segments],
                          2) == status
    # a changed cutoff is another definition: a geometry recorded before it disagrees
    moved = spec.model_copy(deep=True)
    moved.measure["polar"].distance.cutoff_angstrom = 4.0
    assert geometry_sha256(moved) != geometry_sha256(spec)


POLAR = {"quantity": "pair_distance", "over": "release",
         "pairs": {"oxygen": ["LIG:O1", "A:SER12:OG"]}}
# (the measurement, the regime, the alignment atoms; the fields refused): a pair distance
# over every release binds; another quantity or stage, another field, two receptor atoms,
# any measurement under a site-only regime, or fewer than three distinct alignment atoms
MEASURES = [
    (POLAR, "R1", ["A:ALA10:CA", "A:GLY11:CA", "A:SER12:CA"], []),
    ({**POLAR, "over": "refine"}, "R1", None, ["measure.polar.over"]),
    ({**POLAR, "reference": "x"}, "R1", None, ["measure.polar.reference"]),
    ({**POLAR, "pairs": {"oxygen": ["A:SER12:OG", "A:SER13:OG"]}}, "R1", None,
     ["measure.polar.pairs.oxygen"]),
    (POLAR, "R3", None, ["measure.polar"]),
    (POLAR, "R1", ["A:ALA10:CA", "A:ALA10:CA", "A:SER12:CA"], ["site.alignment_atoms"]),
]


@pytest.mark.parametrize("measure,regime,alignment,refused", MEASURES)
def test_a_placements_measurements_bind_pair_distances_over_releases_alone(
        measure, regime, alignment, refused):
    from myrmidon.workflows.ligand_placement.measures import measure_problems

    spec = _placement_spec(**{"measure": {"polar": measure}, "design.regime": regime,
                              "site.alignment_atoms": alignment})
    assert [p.split(": ")[0] for p in measure_problems(spec)] == refused


def test_the_reserved_map_stays_sealed_through_collection(ws_ctx):
    from dataclasses import replace

    from tests.unit.orchestration.test_report import _pose_spec, _ran, _screen

    from myrmidon.core.simulation import write_protocol
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.files import FileReadRequest, read_file
    from myrmidon.workflows.ligand_placement.evidence import evidence

    ws, design = ws_ctx.workspace, _screen(releases=1)
    write_protocol(ws, _pose_spec(design))
    reserved = ws.resolve(design.reserved_map)
    reserved.parent.mkdir()
    reserved.write_text("reserved")
    ws.resolve(design.work_map).write_text("work")
    alias = ws.root / "alias"
    alias.symlink_to(reserved)
    sibling = Workspace.create(ws.root.parent / "reader", "reader", origin=ws.origin)
    readers = [(ws_ctx, design.reserved_map), (ws_ctx, "alias"),
               (replace(ws_ctx, workspace=sibling), str(reserved))]
    for stage in ("A_on", "A_off1", "B_on"):
        _ran(ws, stage)

    def reads():
        return [read_file(ctx, FileReadRequest(path=path)) for ctx, path in readers]

    before = reads()
    _ran(ws, "B_off1")
    after = reads()
    assert read_file(ws_ctx, FileReadRequest(path=design.work_map)).ok
    attempts = before + after
    assert [r.error.code if r.error else None for r in attempts] == ["FILE_SEALED"] * len(attempts)
    assert evidence(ws, design, ws.ledger.events())["reserved_opened_at"] is None
