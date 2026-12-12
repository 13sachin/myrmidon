"""A ligand placement: its spec, compiled to the same stages for every candidate and to a
mandate that holds each refinement's and release's engine keys and pins what was approved."""

import copy
from pathlib import Path

import pytest
import yaml

#: the template's undecided fields, as a researcher settles them
DECIDED = {"design.regime": "R1", "refinement.force_constant": 1000.0,
           "figures.contour": "1.5 sigma"}
#: the ligand's atoms as a candidate places them in the maps' frame (Å)
LIGAND = [("C1", (16.0, 10.0, 10.0)), ("O1", (17.0, 10.7, 10.0)), ("O2", (17.0, 9.3, 10.0)),
          ("H1", (17.6, 11.4, 10.0))]
#: the translation each build moves its system by into the box (nm)
BOXED_BY = (0.2, 0.3, 0.4)
#: one candidate's stages after its preparation, its releases by number
PREPARED = ("em", "nvt", "npt", "refine")

# (the candidates, releases of each, the reserved map, the candidate whose build moved an
# atom of the ligand apart, the stages compiled, the fields that kept it from compiling)
CASES = [
    (["placement_a", "placement_b"], 2, "maps/half_2.mrc", None,
     [f"{c}_{s}" for c in ("placement_a", "placement_b")
      for s in (*PREPARED, "release_1", "release_2")], []),
    (["a", "b", "c"], 1, None, None,
     [f"{c}_{s}" for c in "abc" for s in (*PREPARED, "release_1")], []),
    (["placement_a", "placement_b"], 2, "maps/half_2.mrc", "placement_b", [],
     ["design.candidates.placement_b"]),
]


def _set(data: dict, path: str, value) -> None:
    *parents, last = path.split(".")
    for part in parents:
        data = data[part]
    data[last] = value


def _built(ws, candidate: str, moved: bool) -> dict[str, str]:
    """A candidate built with one receptor atom and one water, every atom moved by
    ``BOXED_BY`` into the box; with ``moved``, one ligand atom moved further."""
    rows = [("1ALA", "CA", (12.0, 10.0, 10.0)),
            *(("1LIG", name, (x + 0.4 * (moved and n == 1), y, z))
              for n, (name, (x, y, z)) in enumerate(LIGAND)), ("2SOL", "OW", (20.0, 12.0, 9.0))]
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


@pytest.mark.parametrize("candidates,releases,reserved,moved,stages,problems", CASES)
def test_a_ligand_placement_spec_compiles_to_its_stage_graph_and_mandate(
        ws_ctx, candidates, releases, reserved, moved, stages, problems):
    from myrmidon import knowledge
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.core.study_spec import spec_model, undecided
    from myrmidon.orchestration.spec import archive_spec, compile_spec, spec_problems

    ws = ws_ctx.workspace
    template = yaml.safe_load((Path(knowledge.__file__).parent / "specs"
                               / "ligand_placement.yaml").read_text())
    assert undecided(spec_model(template).model_validate(template)) == list(DECIDED)
    data = copy.deepcopy(template)
    for path, value in {**DECIDED, "design.candidates": {c: f"in/{c}.pdb" for c in candidates},
                        "releases.count": releases, "maps.work": "maps/half_1.mrc",
                        "maps.reserved": reserved}.items():
        _set(data, path, value)
    (ws.root / "in").mkdir()
    (ws.root / "maps").mkdir()
    for c in candidates:
        (ws.root / "in" / f"{c}.pdb").write_text("".join(
            f"HETATM{n:5d} {name:<4} LIG A   1    " + "".join(f"{x:8.3f}" for x in at)
            + f"  1.00  0.00           {name[0]}\n" for n, (name, at) in enumerate(LIGAND, 1)))
    for path in filter(None, (data["maps"]["work"], reserved)):
        (ws.root / path).write_bytes(b"a map")
    systems = {c: _built(ws, c, c == moved) for c in candidates}
    spec = spec_model(data).model_validate(data)
    archived = archive_spec(ws, yaml.safe_dump(data))

    out = compile_spec(ws_ctx, spec, systems, archived)
    protocol = SimulationSpec.model_validate({
        "system": {"files": out.protocol.get("system_files", [])},
        "stages": out.protocol.get("stages", [])})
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
            "maps/half_1.mrc", reserved)),
        *(path for c in candidates[1:] for path in systems[c].values())} if stages else set())
