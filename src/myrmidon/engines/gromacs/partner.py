"""GROMACS as the classical partner of a coupled calculation."""

from pathlib import Path

from myrmidon.core.manifest import Context
from myrmidon.core.tool import ToolContext
from myrmidon.engines.gromacs.collect import collect_partner, partner_prefix
from myrmidon.engines.gromacs.common import gmx_bin
from myrmidon.engines.gromacs.run import run_input_held, tpr_facts
from myrmidon.engines.partner import (
    IsolatedTopology,
    IsolationRequest,
    PartnerCollection,
    PartnerCollectionRequest,
    PartnerCommand,
    PartnerCommandRequest,
    PartnerEngine,
    PartnerFacts,
    RerunRequest,
    TopologyGraph,
)
from myrmidon.engines.reading import Reading


class GromacsPartner:
    """The executable arguments and evidence owned by the MM engine."""

    def topology_graph(self, ctx: ToolContext, topology: Path, structure: Path,
                       context: Context) -> Reading[TopologyGraph | None]:
        from myrmidon.engines.gromacs.topology_graph import topology_graph

        return topology_graph(ctx, topology, structure, context)

    def index_atoms(self, path: Path, group: str) -> Reading[tuple[int, ...]]:
        from myrmidon.engines.gromacs.index import ndx_groups

        result: Reading[tuple[int, ...]] = Reading(())
        try:
            groups = [atoms for name, atoms in ndx_groups(path.read_text()) if name == group]
            if len(groups) != 1 or not groups[0] or len(set(groups[0])) != len(groups[0]):
                raise ValueError("expected one nonempty QM group with unique atom IDs")
            result.value = tuple(groups[0])
        except (OSError, ValueError) as exc:
            result.skip("QM index group", group, str(exc), file=str(path))
        return result

    def command(self, ctx: ToolContext, request: PartnerCommandRequest) -> PartnerCommand:
        return PartnerCommand(
            (gmx_bin(ctx), "mdrun", "-s", str(request.run_input), "-deffnm", request.prefix),
            f"{request.prefix}.stdout", f"{request.prefix}.stderr")

    def collect(self, ctx: ToolContext,
                request: PartnerCollectionRequest) -> PartnerCollection:
        return PartnerCollection(collect_partner(ctx, request), partner_prefix(request))

    def facts(self, ctx: ToolContext, run_input: Path) -> Reading[PartnerFacts]:
        read = tpr_facts(ctx, run_input)
        value = read.value.get("integrator")
        # the output intervals as its compile stated them (run.py::compiled_facts)
        held = run_input_held(run_input).value
        steps = {key: int(held[key]) if str(held.get(key, "")).lstrip("-").isdigit() else None
                 for key in ("nstxout", "nstfout")}
        return Reading(PartnerFacts(str(value) if value is not None else None,
                                    steps["nstxout"], steps["nstfout"]), read.unread)

    def rerun_input(self, coupled_input: Path, destination: Path) -> Path:
        return rerun_input(coupled_input, destination)

    def relocate_topology(self, ctx: ToolContext, topology: Path, directory: Path) -> Path:
        from myrmidon.engines.gromacs.itp import relocated

        data = ctx.engines.get("gromacs")
        return relocated(topology, directory,
                         (Path(data.data_dir),) if data is not None and data.data_dir else ())

    def rerun_forces(self, ctx: ToolContext, request: RerunRequest) -> Path:
        return rerun_forces(ctx, request)

    def isolate_moleculetype(self, ctx: ToolContext,
                             request: IsolationRequest) -> IsolatedTopology:
        return isolate_moleculetype(ctx, request)

    def bundle_topology(self, ctx: ToolContext, topology: Path,
                        directory: Path) -> tuple[Path, tuple[Path, ...]]:
        return bundle_topology(ctx, topology, directory)


#: the stage template whose fixed values make a coupled run's MM half a classical rerun
RERUN_TEMPLATE = "gromacs.single_point_calculation"
#: what only the coupled integrator reads: dropped from a classical rerun
COUPLED_ONLY = ("qmmm_grps",)


def rerun_parameters(coupled: Path) -> tuple[dict[str, str], dict[str, str]]:
    """(values, origin of each) of a classical rerun with a coupled run's interactions: the
    coupled parameter file's keys, less those only the coupled integrator reads, under the
    classical single point's own fixed values (``integrator = md``, no constraints, forces
    of every frame). Refused as ``FM_RERUN_COUPLED`` when the result would still run the
    coupled integrator: GROMACS then leaves the QM atoms' Coulomb and Lennard-Jones forces
    out, and a fit subtracting them absorbs those interactions into its parameters
    (MiMiCPy fm refuses such a file for the same reason)."""
    from myrmidon.core.tool import Refused
    from myrmidon.core.validation import Precondition
    from myrmidon.engines.gromacs.mdp import format_mdp_value, parse_mdp_file
    from myrmidon.knowledge.catalog import canonical
    from myrmidon.knowledge.methods import TemplateStore

    template = TemplateStore.builtin().get(RERUN_TEMPLATE)
    values = {k: v for k, v in parse_mdp_file(coupled).items() if k not in COUPLED_ONLY}
    origin = {k: f"file:{coupled.name}" for k in values}
    for key, form in template.parameters.items():
        if form.value is not None:
            values[canonical(key)] = format_mdp_value(form.value)
            origin[canonical(key)] = f"template:{template.ref}"
    # the rule fm itself refuses by (cli/fm.py): the coupled integrator or any QM/MM key
    if values.get("integrator") == "mimic" or any(k.startswith("qmmm") for k in values):
        raise Refused([Precondition(
            id="FM_RERUN_COUPLED", message=f"the rerun of {coupled.name} would run the coupled "
            "integrator, which leaves the QM atoms' classical nonbonded forces out of what a "
            "fit subtracts", suggestion=f"restore {RERUN_TEMPLATE}'s integrator")])
    return values, origin


def rerun_input(coupled: Path, destination: Path) -> Path:
    """The classical rerun's parameter file (``rerun_parameters``) written at
    ``destination``."""
    from myrmidon.engines.gromacs.mdp import render_mdp

    values, origin = rerun_parameters(coupled)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_mdp(values, origin, [f"classical rerun with {coupled.name}'s "
                                                       "interactions"]))
    return destination


def rerun_forces(ctx: ToolContext, request: RerunRequest) -> Path:
    """The forces of recorded frames under a topology, as GROMACS computes them: a classical
    rerun compiled and run in ``request.directory`` (mdrun -rerun moves no atom: it computes
    each frame's forces once, the cost a session envelope bounds), its trajectory returned.
    A compile or run that fails is refused as ``FM_RERUN_FAILED`` with GROMACS's words."""
    from myrmidon.core.tool import Refused
    from myrmidon.core.validation import Precondition
    from myrmidon.engines import process
    from myrmidon.engines.gromacs.common import run_gmx

    d, name = request.directory, request.name
    mdp = rerun_input(request.coupled_input, d / f"{name}.mdp")
    tpr, trr = d / f"{name}.tpr", d / f"{name}.trr"
    steps = [["grompp", "-f", mdp, "-c", request.structure, "-p", request.topology, "-o", tpr,
              "-po", d / f"{name}.mdout.mdp"],
             ["mdrun", "-s", tpr, "-rerun", request.trajectory, "-o", trr, "-e",
              d / f"{name}.edr", "-g", d / f"{name}.log", "-ntomp", "1"]]
    for args in steps:
        proc = (run_gmx(ctx, args, cwd=d) if args[0] == "grompp" else
                process.run(ctx, "gromacs", [gmx_bin(ctx), *args], d, timeout=3600))
        if proc.returncode != 0:
            said = (proc.stderr or proc.stdout).strip().splitlines()[-12:]
            raise Refused([Precondition(
                id="FM_RERUN_FAILED", message=f"gmx {args[0]} of the rerun {name} failed: "
                + " ".join(said)[-600:], suggestion="read the rerun's files in "
                f"{d.name}; the topology or the frames do not compile together")])
    return trr


def _forces(structure: Path, trajectory: Path):
    """Every frame's forces of a rerun's trajectory, read by MDAnalysis."""
    import MDAnalysis as mda
    import numpy as np

    universe = mda.Universe(str(structure), str(trajectory))
    return np.array([universe.atoms.forces.copy() for _ in universe.trajectory])


def isolate_moleculetype(ctx: ToolContext, request: IsolationRequest) -> IsolatedTopology:
    """One copy of a molecule as a moleculetype of its own (itp.py::isolate_copy), held to
    the parent's forces on the structure before anything is fitted on it: a derivation that
    changed what any atom feels is refused as ``FM_ISOLATION_NOT_EQUIVALENT``."""
    import numpy as np

    from myrmidon.core.tool import Refused
    from myrmidon.core.validation import Precondition
    from myrmidon.engines.gromacs.itp import IsolationRefused, isolate_copy

    data = ctx.engines.get("gromacs")
    search = (Path(data.data_dir),) if data is not None and data.data_dir else ()
    try:
        derived, written, molecule, copy, types = isolate_copy(
            request.topology, search, list(request.atoms), request.name, request.directory,
            list(request.clone_atoms))
    except IsolationRefused as exc:
        raise Refused([Precondition(id=exc.code, message=str(exc),
                                     suggestion="name atoms of one copy of one molecule")]) from exc
    reruns = [rerun_forces(ctx, RerunRequest(top, request.structure, request.structure,
                                             request.coupled_input, request.directory,
                                             f"{request.name}_{which}"))
              for which, top in (("parent", request.topology), ("isolated", derived))]
    parent, isolated = (_forces(request.structure, trr) for trr in reruns)
    largest = float(np.abs(parent).max()) or 1.0
    difference = float(np.abs(isolated - parent).max()) / largest
    if not difference <= request.tolerance:
        raise Refused([Precondition(
            id="FM_ISOLATION_NOT_EQUIVALENT", message=f"{derived.name} changes the forces on "
            f"the structure by {difference:.2e} of the largest, above {request.tolerance:g}: "
            "the derivation changed an interaction", suggestion=f"compare {derived.name} with "
            f"{request.topology.name}")])
    return IsolatedTopology(derived, tuple(written), molecule, copy, types, difference)


def bundle_topology(ctx: ToolContext, topology: Path,
                    directory: Path) -> tuple[Path, tuple[Path, ...]]:
    """A topology staged as a portable bundle in ``directory`` (itp.py::bundled), held to
    what it was staged from before anything runs on it: copied alone into an isolated
    directory, every include resolves inside the copy or on GROMACS's force-field path, and
    the copy reads, its includes inlined, what the topology reads. A bundle that does not is
    refused as ``FM_TOPOLOGY_BUNDLE_BROKEN``. Returns (the bundle's topology, every file
    in it)."""
    import shutil
    import tempfile

    from myrmidon.core.tool import Refused
    from myrmidon.core.validation import Precondition
    from myrmidon.engines.gromacs.itp import bundle_problems, bundled, expanded_topology

    data = ctx.engines.get("gromacs")
    search = (Path(data.data_dir),) if data is not None and data.data_dir else ()
    top, written = bundled(topology, directory, search)
    with tempfile.TemporaryDirectory() as held:
        alone = Path(held) / directory.name
        shutil.copytree(directory, alone)
        moved = alone / top.relative_to(directory)
        problems = [f"{inc} ({why})" for inc, why in bundle_problems(moved, alone, search)]
        if not problems and (expanded_topology(moved, search)[0]
                             != expanded_topology(topology, search)[0]):
            problems = [f"{top.name} reads otherwise than {topology.name}"]
    if problems:
        raise Refused([Precondition(
            id="FM_TOPOLOGY_BUNDLE_BROKEN", message=f"{topology.name} does not stand as a "
            f"bundle of its own: {'; '.join(problems)}", suggestion="write every file the "
            "topology includes beside it, or on GROMACS's force-field path")])
    return top, tuple(written)


PARTNER: PartnerEngine = GromacsPartner()


def seed_findings(ctx: ToolContext, _spec, stage, _structure, _rules=()) -> list:
    """A classical compiled seed's tpr compiled for the MiMiC integrator: mdrun would wait for
    a QM partner the stage never starts."""
    from myrmidon.core.validation import Precondition

    seed = getattr(stage, "seed", None)
    if seed is None or seed.deck("cpmd_input") is not None:
        return []
    tpr = seed.deck("tpr")
    if tpr is None:
        return []
    read = PARTNER.facts(ctx, ctx.workspace.resolve(tpr.pin.path))
    found = list(read.findings(tpr.destination))
    if read.value.integrator == "mimic":
        found.append(Precondition(id="SEED_INTEGRATOR_COUPLED", message=(
            f"{tpr.destination} is compiled for the MiMiC integrator, and stage {stage.name} "
            "carries no CPMD input to couple it to"), suggestion="seed the CPMD input beside "
            "it on a coupled stage, or a tpr compiled for a classical integrator"))
    return found
