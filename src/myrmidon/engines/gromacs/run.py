"""What a run's input says about the run it will be: grompp's warnings, and whether the
booked walltime can cover the dynamics or the minimisation it carries."""

from __future__ import annotations

import json
import re
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, fresh_path, sha256_cached
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.gromacs.common import run_gmx

_WARNING_BLOCK_RE = re.compile(r"WARNING \d+ \[[^\]]*\]:\s*\n((?:\s{2,}.*\n?)+)")
_NET_CHARGE_RE = re.compile(r"System has non-zero total charge:\s*(-?[\d.]+)")


#: grompp's input errors: where, and what
_ERROR_BLOCK_RE = re.compile(
    r"ERROR \d+ \[file ([^,\]]+)(?:, line (\d+))?\]:[ \t]*\n((?:[ \t]{2,}.*\n?)+)")
#: a fatal error's own lines, up to the troubleshooting boilerplate every one ends with
_FATAL_RE = re.compile(r"Fatal error:\n(.*?)(?:\n\s*\n|\nFor more information|\Z)", re.S)


def first_error(text: str, otherwise: str) -> str:
    """The first error a GROMACS program names in its output, in its own words; else
    ``otherwise``."""
    found = grompp_errors(text)
    return found[0].message if found else otherwise


def grompp_errors(stderr: str) -> list[Finding]:
    """What made grompp stop, in its own words without the boilerplate after them: each
    ``ERROR n [file, line]`` block, else the fatal error's lines — except the fatal error
    that only counts the warnings, which the WARNING findings already say."""
    found = [Finding(id="GROMPP_ERROR",
                     message=f"{path}{f', line {line}' if line else ''}: "
                     + " ".join(text.split()))
             for path, line, text in _ERROR_BLOCK_RE.findall(stderr)]
    if not found:
        found = [Finding(id="GROMPP_FATAL", message=" ".join(m.split()))
                 for m in _FATAL_RE.findall(stderr)
                 if m.strip() and not m.lstrip().startswith("Too many warnings")]
    return found


def grompp_warnings(stderr: str) -> list[Finding]:
    """GROMACS' NOTEs, WARNINGs and errors re-parsed into structured findings. A WARNING
    is what -maxwarn would have hidden; the net-charge one carries the number
    and the fix, because 'silence it' is the plausible wrong path."""
    found = [
        Finding(id="GROMPP_NOTE", message=m.strip())
        for m in re.findall(r"NOTE \d+ \[[^\]]*\]:\s*\n((?:\s{2,}.*\n?)+)", stderr)
    ]
    charge = _NET_CHARGE_RE.search(stderr)
    for block in _WARNING_BLOCK_RE.findall(stderr):
        text = " ".join(block.split())
        if "net charge" in text.lower() and charge:
            found.append(
                Finding(
                    id="GROMPP_NET_CHARGE",
                    message=f"system net charge {charge.group(1)} e with Ewald electrostatics: "
                    "GROMACS would add a uniform background charge and the dynamics would be "
                    "of the wrong system. Neutralise it with system_build given this "
                    "structure and topology (solvate false when it holds its water), then "
                    "grompp the neutral system it returns. " + text,
                )
            )
        else:
            found.append(Finding(id="GROMPP_WARNING", message=text))
    return found + grompp_errors(stderr)


def throughput_warning(length_ns: float, walltime_min: int, ctx: ToolContext) -> Finding:
    """Does the booked walltime cover the run? The harness cannot know this
    machine's ns/day, but it can compute what the booking *requires* and compare
    it with the plausible ceiling in the machine config — a job that needs more
    stops at the time limit with a partial trajectory, which is not the run
    that was asked for. The ceiling is the machine config's estimate, so the finding
    informs the caller rather than refusing the call."""
    cap = ctx.config.compute.plausible_ns_per_day
    required = length_ns / (walltime_min / 1440.0)
    reach = round(cap * walltime_min / 1440.0, 3)
    if required > cap:
        return Finding(
            id="WALLTIME_INSUFFICIENT",
            message=f"the run is {length_ns:g} ns; {walltime_min} min of walltime would need "
            f"{required:.0f} ns/day, above this machine's plausible ceiling of {cap:g} ns/day "
            f"(compute.plausible_ns_per_day) — mdrun will stop at the time limit after roughly "
            f"{reach:g} ns, not the run that was asked for. Book enough walltime (and the "
            "core-hours that implies), split into checkpointed segments, or report that the "
            "run does not fit the allowance.",
        )
    return Finding(
        id="RUN_LENGTH",
        message=f"the run is {length_ns:g} ns; {walltime_min} min needs {required:.0f} ns/day",
    )


def minimisation_warning(
    nsteps: int, n_atoms: int, walltime_min: int, ctx: ToolContext
) -> Finding:
    """Can the booked walltime cover a minimisation? Its size is steps × atoms, and the
    machine config says how fast that goes here. A minimisation killed at the time limit
    leaves no converged structure, and a box many times the intended size is the usual
    reason the booking falls short."""
    rate = ctx.config.compute.plausible_em_atom_steps_per_s
    capacity = rate * walltime_min * 60
    reach = int(capacity / max(n_atoms, 1))
    if nsteps * n_atoms > capacity:
        return Finding(
            id="EM_WALLTIME_INSUFFICIENT",
            message=f"minimising {n_atoms} atoms for up to {nsteps} steps: at this "
            f"machine's plausible {rate:g} atom-steps/s "
            f"(compute.plausible_em_atom_steps_per_s) a {walltime_min} min booking "
            f"reaches about {reach} steps, so the job is killed at the time limit "
            "unless it converges first. Book more walltime, or check that the system is "
            "the size you meant — an unexpectedly large box is the usual cause.",
            suggestion="raise walltime_min, or check the atom count against the system "
            "you intended",
        )
    return Finding(
        id="EM_LENGTH",
        message=f"minimising {n_atoms} atoms, at most {nsteps} steps; {walltime_min} min "
        f"covers about {reach} steps here",
    )


def posres_defines(mdp: Path) -> list[str]:
    """The restraint switches the mdp's ``define`` turns on: the ``-DPOSRES*`` a topology's
    builders write, and the one rows generated for a stage are guarded by."""
    from myrmidon.engines.gromacs.mdp import parse_mdp_file
    from myrmidon.engines.gromacs.restraints import GENERATED

    return [d for d in parse_mdp_file(mdp).get("define", "").split()
            if d.startswith("-DPOSRES") or d == f"-D{GENERATED}"]


def grompp(ctx: ToolContext, mdp: Path, structure: Path, topology: Path, index: Path | None,
           reference: Path | None, tpr: Path, cwd: Path, max_warn: int = 0, *,
           mdp_name: str = "", structure_name: str = "",
           preprocessed: Path | None = None) -> Observation:
    """grompp as one call: the run input it wrote and its own notes as findings, or why it
    stopped; with ``preprocessed``, the topology as it read it written there too.
    Restraints the mdp switches on hold atoms where the run starts unless told otherwise."""
    from myrmidon.engines.gromacs.common import tail

    mdout = cwd / "mdout.mdp"
    args = ["grompp", "-f", str(mdp), "-c", str(structure), "-p", str(topology),
            "-o", str(tpr), "-po", str(mdout), "-maxwarn", str(max_warn)]
    if preprocessed is not None:
        args += ["-pp", str(preprocessed)]
    if index is not None:
        args += ["-n", str(index)]
    notes: list[Finding] = []
    defines = posres_defines(mdp)
    if defines and reference is None:
        reference = structure
        notes.append(Finding(
            id="GROMPP_RESTRAINT_REFERENCE_DEFAULTED",
            message=f"{mdp_name or mdp.name} switches position restraints on "
            f"({' '.join(defines)}) and no restraint_reference was given: they hold atoms at "
            f"{structure_name or structure.name}, the structure this run starts from"))
    if reference is not None:
        args += ["-r", str(reference)]
    proc = run_gmx(ctx, args, cwd=cwd)
    command = list(proc.args)
    engine_notes = grompp_warnings(proc.stderr)
    notes += engine_notes
    if proc.returncode != 0 or not tpr.exists():
        errors = [w for w in engine_notes if w.id in ("GROMPP_ERROR", "GROMPP_FATAL")]
        warned = [w.id for w in engine_notes if w.id in ("GROMPP_WARNING", "GROMPP_NET_CHARGE")]
        hint = ("neutralise first: system_build with this structure and topology (solvate "
                "false when it holds its water) adds the counter-ions; this grompp then runs on "
                "the structure and topology it returns"
                if "GROMPP_NET_CHARGE" in warned else
                "fix what grompp's error names" if errors else
                "read grompp's words in the log tail and fix the cause; max_warn only hides it")
        first = (errors or [w for w in engine_notes if w.id in warned])[:1]
        return Observation(
            ok=False,
            summary=f"grompp failed (exit {proc.returncode})"
            + (f": {errors[0].message}" if errors else
               f" on grompp warning(s) {warned} — read them, fix the cause; max_warn only "
               "hides them" if warned else " — see log tail"),
            command=command,
            findings=notes,
            log_tail=tail(proc.stderr, 40),
            error=ToolError(code=first[0].id if first else "GROMPP_FAILED",
                            message=first[0].message if first
                            else f"grompp exited {proc.returncode}", hint=hint),
        )
    write_sidecar(tpr, run_input=compiled_facts(tpr, mdout, structure, mdp))
    return Observation(
        ok=True,
        summary=f"Run input written: {ctx.workspace.relpath(tpr)}"
        + (f" ({len(notes)} grompp note(s) attached)" if notes else ""),
        command=command,
        findings=notes,
        artifacts=[ArtifactRef.from_path(tpr, "tpr", root=ctx.workspace.root)],
    )


def compile_stage_run_input(ctx: ToolContext, mdp: Path, files: dict[str, Path], stage_dir: Path,
                            name: str, max_warn: int = 0, system: dict | None = None
                            ) -> Observation | None:
    """A stage's .tpr, one per stage since the output stride is the stage's own. The engine's
    checks of the mdp judge it first, and a blocking one refuses as grompp's own error does.
    With ``system`` (its ``manifest``, and the atoms the stage's restraints hold, or None
    when not checked), the topology grompp preprocessed is held to the manifest atom by atom
    and to those restraints, and what it is to them is written beside the run input. None
    while the stage's structure or topology is not yet there."""
    from myrmidon.engines.gromacs.mdp import parse_mdp_file, validate_mdp
    from myrmidon.knowledge.catalog import for_engine

    structure, topology = files.get("structure"), files.get("topology")
    if structure is None or topology is None:
        return None
    found, _ = validate_mdp(parse_mdp_file(mdp), for_engine(ctx.engines, "gromacs"))
    if max_warn > 0:
        found.append(Finding(
            id="GROMPP_MAXWARN",
            message=f"max_warn={max_warn} suppresses grompp's own warnings (net charge under PME, "
            "mismatched constraints, ...). Each suppressed warning is a physics decision: fix "
            "the cause rather than carry it into the run input that runs dynamics."))
    stopping = [f for f in found if f.severity == "block"]
    if stopping:
        return Observation(
            ok=False, summary=f"{mdp.name} would not run as meant: "
            + " ".join(f.message for f in stopping),
            findings=found,
            error=ToolError(code=stopping[0].id, message=stopping[0].message,
                            hint=stopping[0].suggestion or ""))
    # a job queued on the last one reads that one: a compile never overwrites a run input
    tpr = fresh_path(stage_dir / f"{name}.tpr")
    pp = tpr.with_suffix(".pp.top") if system is not None else None
    out = grompp(ctx, mdp, structure, topology, files.get("index"),
                 files.get("restraint_reference"), tpr, stage_dir, max_warn, preprocessed=pp)
    out.findings = [*found, *out.findings]
    if out.ok and system is not None:
        return _held_to_manifest(ctx, out, tpr, pp, system)
    return out


def _held_to_manifest(ctx: ToolContext, out: Observation, tpr: Path, pp: Path,
                      system: dict) -> Observation:
    """The compiled run input as its preprocessed topology stands to the system's manifest,
    written beside it (``<tpr>.myrmidon.json``); refused when its atoms are not the
    manifest's or its restraints hold other atoms than the stage asks."""
    from myrmidon.engines.gromacs.restraints import preprocessed_check

    record, refused = preprocessed_check(pp.read_text(errors="replace"), system["manifest"],
                                         system.get("restrained"))
    record = {"written_by": "stage_prepare", "preprocessed": ctx.workspace.relpath(pp),
              **record}
    sidecar = write_sidecar(tpr, **record)
    out.artifacts.append(ArtifactRef.from_path(sidecar, "provenance", root=ctx.workspace.root))
    if refused:
        code = "RUN_INPUT_LAYOUT" if record["layout"] != "verified" else "RESTRAINT_COVERAGE"
        out.ok = False
        out.summary = f"{tpr.name} is not the stage asked: " + "; ".join(refused)
        out.error = ToolError(code=code, message=refused[0], hint=(
            "the stage's restraints are met by the switches the manifest verified, or by rows "
            "generated for them: prepare the stage again without a define of your own"
            if code == "RESTRAINT_COVERAGE" else "compile it on the system's own topology, "
            "or one that lays its atoms out the same"))
        out.findings.append(Finding(id=code, message="; ".join(refused)))
    return out


_TPR_FIELD_RE = re.compile(
    r"^\s*(nsteps|dt|init-step|integrator|natoms)\s*=\s*(\S+)", re.MULTILINE
)


#: integrators that minimise: they take steps, not time, so "the run is 0.05 ns" is not
#: a statement about them and a ns/day ceiling cannot judge their walltime
EM_INTEGRATORS = frozenset({"steep", "cg", "l-bfgs"})


#: the fields of a run input its booking and its checks read, as ``gmx dump -s`` names them
TPR_FIELDS = ("nsteps", "dt", "init-step", "integrator", "natoms")
#: what else a compile states of the run it carries: how often it writes its output, which a
#: simulated run's files follow
OUTPUT_FIELDS = ("nstxout", "nstvout", "nstfout", "nstxout-compressed", "nstenergy")


def _sidecar(tpr: Path) -> Path:
    return tpr.with_name(tpr.name + ".myrmidon.json")


def write_sidecar(tpr: Path, **fields) -> Path:
    """``fields`` written into the run input's sidecar, beside what it already holds."""
    sidecar = _sidecar(tpr)
    try:
        held = json.loads(sidecar.read_text())
    except (OSError, ValueError):
        held = {}
    sidecar.write_text(json.dumps({**held, **fields}, indent=1))
    return sidecar


def compiled_facts(tpr: Path, mdout: Path, structure: Path, mdp: Path | None = None
                   ) -> dict[str, str]:
    """The :data:`TPR_FIELDS` and :data:`OUTPUT_FIELDS` of a run input as its compile stated
    them, with the structure it was compiled from and the run input's sha256 they hold for.
    A value the mdp states is the run input's: grompp compiles these fields as given or stops
    on them, never alters one; grompp's record (``-po``) adds the defaults the mdp leaves to
    the engine; the structure gives the atom count."""
    from myrmidon.engines.gromacs.common import read_gro_info
    from myrmidon.engines.gromacs.mdp import canonical, parse_mdp_file

    params = {**(parse_mdp_file(mdout) if mdout.is_file() else {}),
              **(parse_mdp_file(mdp) if mdp is not None and mdp.is_file() else {})}
    facts = {key: params[canonical(key)] for key in (*TPR_FIELDS, *OUTPUT_FIELDS)
             if canonical(key) in params}
    facts["structure"] = str(structure.resolve())
    if structure.suffix == ".gro":
        facts["natoms"] = str(read_gro_info(structure)[0])
    elif structure.suffix == ".pdb":  # the atoms of its first model
        lines = structure.read_text(errors="replace").splitlines()
        end = next((i for i, ln in enumerate(lines) if ln.startswith("ENDMDL")), len(lines))
        facts["natoms"] = str(sum(ln.startswith(("ATOM", "HETATM")) for ln in lines[:end]))
    return {"sha256": sha256_cached(tpr), **facts}


def run_input_held(tpr: Path) -> dict[str, str]:
    """What the run input's compile stated of it (:func:`compiled_facts`), while the file is
    the one compiled; empty otherwise."""
    try:
        held = json.loads(_sidecar(tpr).read_text()).get("run_input", {})
    except (OSError, ValueError, AttributeError):
        return {}
    return held if held.get("sha256") == sha256_cached(tpr) else {}


def tpr_facts(ctx: ToolContext, tpr) -> dict[str, str]:
    """What the .tpr says about the run it carries: the facts its compile wrote beside it,
    while the file is the one compiled and they are all there; else read with
    ``gmx dump -s``."""
    held = run_input_held(tpr)
    if all(k in held for k in TPR_FIELDS):
        return {k: held[k] for k in TPR_FIELDS}
    proc = run_gmx(ctx, ["dump", "-s", str(tpr)], cwd=tpr.parent)
    return dict(_TPR_FIELD_RE.findall(proc.stdout))


def tpr_run_length_ns(ctx: ToolContext, tpr) -> float | None:
    """Simulated time the .tpr carries (nsteps × dt, minus init-step), read
    with ``gmx dump -s`` — the number a walltime booking has to be able to cover."""
    fields = tpr_facts(ctx, tpr)
    try:
        nsteps, dt = int(fields["nsteps"]), float(fields["dt"])
    except (KeyError, ValueError):
        return None
    if nsteps < 0:
        return None  # -1: run until stopped
    return round(max(0, nsteps - int(fields.get("init-step", 0))) * dt / 1000.0, 6)


def beside(ctx: ToolContext, run_input: Path) -> Path:
    """Where a run writes: beside the file it runs on (its .tpr, the checkpoint it continues)
    when the study holds it, so the outputs and what they came from stay together for anyone
    reading the files; else the study's own run stage (a file the researcher brought)."""
    root = ctx.workspace.root.resolve()
    return (run_input.parent if run_input.resolve().is_relative_to(root)
            else ctx.workspace.stage("run"))


def mdrun_walltime(ctx: ToolContext, tpr, cores: int, ns: float | None = None
                   ) -> tuple[int | None, str]:
    """(minutes, why) the run a .tpr carries needs here: a minimisation's fixed walltime
    from the stage templates, a dynamics run's length at the pace this study's runs, then
    this machine's, measured (knowledge/stage.py); (None, "") when the .tpr says neither."""
    from myrmidon.execution.pace import read_paces, study_paces
    from myrmidon.knowledge.stage import TemplateStore, booked_minutes, walltime

    fields = tpr_facts(ctx, tpr)
    if fields.get("integrator") in EM_INTEGRATORS:
        fixed = next((t.pricing["walltime_min"] for t in TemplateStore.default().all()
                      if t.engine == "gromacs" and "minimize" in t.kinds
                      and "walltime_min" in t.pricing), None)
        return (booked_minutes(fixed, 0), f"{fixed:g} min, the walltime for a minimisation"
                ) if fixed else (None, "")
    ns = ns or tpr_run_length_ns(ctx, tpr)
    try:
        atoms = int(fields["natoms"])
    except (KeyError, ValueError):
        atoms = None
    if not ns:
        return None, ""
    minutes, why, measured = walltime(
        ns=ns, atoms=atoms, cores=cores,
        paces=[*study_paces(ctx.workspace), *read_paces(ctx.config.studies_root)],
        compute=ctx.config.compute, booking=True)
    if not measured:  # a floor is no booking: an unmeasured run gets the machine's least
        least = ctx.config.compute.unmeasured_walltime_min
        return (max(booked_minutes(minutes), least),
                why + f"; booked at least {least} min (compute.unmeasured_walltime_min) "
                "until a run here is measured")
    return booked_minutes(minutes), why


_CPT_OUTPUT_RE = re.compile(r"output filename\s*=\s*(\S+)")


def checkpoint_output_names(ctx: ToolContext, cpt) -> list[str]:
    """The output file names recorded in a checkpoint (``gmx dump -cp``) —
    what mdrun -append will compare VERBATIM against its own -deffnm expansion."""
    from myrmidon.engines.synthetic import written

    held = written(cpt)  # a simulated run's checkpoint states its outputs beside it
    if held is not None:
        return list(held["outputs"])
    proc = run_gmx(ctx, ["dump", "-cp", str(cpt)], cwd=cpt.parent)
    return _CPT_OUTPUT_RE.findall(proc.stdout)


def stage_inputs(ctx: ToolContext, mandate, stage, prepared: dict, continuing: bool) -> dict:
    """What a classical stage's run reads besides what was prepared: to continue, the checkpoint
    its last run left; a frame batch, the trajectory of the run it starts from, with the
    topology it runs on and the structure it builds each frame from."""
    from myrmidon.core.lineage import stage_left, stage_parameters, stage_run

    out: dict[str, str] = {}
    if continuing:
        left = {a.role: a.path for a in stage_left(ctx.workspace, stage.name)}
        if "checkpoint" in left:
            out["checkpoint"] = left["checkpoint"]
            if "tpr" in left:  # the run input that wrote it, however far it had been extended
                out["tpr"] = left["tpr"]
    if frame_batch(stage) and "trajectory" not in prepared:
        begins = mandate.method.starts_from(stage)
        run = stage_run(ctx.workspace, begins.name) if begins else None
        found = next((a.path for a in (run[0] if run else []) if a.role == "trajectory"), None)
        if found:
            out["trajectory"] = found
    if frame_batch(stage):
        for kind in ("topology", "structure", "index"):
            named = next((f.path for f in mandate.system.files if f.kind == kind), None)
            if kind == "topology" and stage.parameters_from:  # the parameter set it runs on
                named = stage_parameters(ctx.workspace, mandate, stage)[0]
            if named and kind not in prepared:
                out[kind] = named
    return out


def frame_batch(stage) -> bool:
    """Whether a classical stage works over frames that exist: a single point recomputes each,
    a minimisation with a scan of frames minimises each."""
    return stage.kind == "single_point" or (
        stage.kind == "minimize" and stage.scan is not None
        and stage.scan.parameter == "frames")


def _frames_in(structure: Path, trajectory: Path) -> int | None:
    """How many frames a trajectory holds, read against its structure; None when it cannot be
    read here, which the batch's own read will say."""
    import MDAnalysis as mda

    try:
        return len(mda.Universe(str(structure), str(trajectory)).trajectory)
    except (OSError, ValueError):
        return None


def job_findings(ctx: ToolContext, stage, inputs: dict[str, Path], walltime_min: int,
                 extend_ps: float | None = None, continuing: bool = False) -> list[Finding]:
    """What stops a classical run or is worth saying of it: the input it must have, whether the
    booked walltime can cover what its .tpr carries, a checkpoint that does not name this run's
    files, a coupled .tpr rerun as if it were classical, frames past a trajectory's end."""
    from myrmidon.core.validation import Precondition

    findings: list[Finding] = []
    if frame_batch(stage) and "trajectory" not in inputs:
        return [Precondition(
            id="STAGE_NO_FRAMES",
            message=f"stage {stage.name} works over frames, and no collected run it starts from "
            "wrote a trajectory",
            suggestion="run the stage it starts from first, or name the frames: inputs "
            "{trajectory: <path>}")]
    if stage.kind == "minimize" and frame_batch(stage):
        if "structure" in inputs:
            total = _frames_in(inputs["structure"], inputs["trajectory"])
            past = [f for f in stage.scan.values if total and not 0 <= int(f) < total]
            if past:
                findings.append(Precondition(
                    id="STAGE_FRAMES_OUT_OF_RANGE",
                    message=f"frame index out of range {past}: the trajectory has {total} frames"))
        return findings
    tpr = inputs.get("tpr")
    if tpr is None:
        return [Precondition(
            id="STAGE_NOT_PREPARED",
            message=f"stage {stage.name} has no compiled run input",
            suggestion=f"stage_prepare stage={stage.name}: its structure and topology must be "
            "there for it to compile")]
    fields = tpr_facts(ctx, tpr)
    if stage.kind == "single_point":
        if fields.get("integrator") == "mimic":
            findings.append(Precondition(
                id="RERUN_TPR_COUPLED",
                message=f"{tpr.name} is a coupled run input: a classical rerun evaluates the MM "
                "side alone and drops the QM region's electrostatics",
                suggestion="build the rerun's run input from a classical stage (a single_point "
                "stage with regime mm, for a force comparison)"))
        return findings
    if "checkpoint" in inputs:
        names = checkpoint_output_names(ctx, inputs["checkpoint"])
        where = beside(ctx, inputs["checkpoint"])
        wrong = [n for n in names if Path(n).stem != stage.name
                 or (Path(n).is_absolute() and Path(n).parent != where)]
        if extend_ps:
            findings.append(throughput_warning(extend_ps / 1000.0, walltime_min, ctx))
        if not names:
            findings.append(Finding(
                id="CPT_UNREADABLE",
                message=f"could not read output names from {inputs['checkpoint'].name} (gmx dump "
                "-cp); cannot verify that this run's files match the run it continues"))
        elif wrong:
            findings.append(Precondition(
                id="CPT_NAME_MISMATCH",
                message=f"the checkpoint records outputs {names[:4]} but this continuation would "
                f"write {stage.name}.* in {where.name}. mdrun -append compares these names "
                "verbatim and aborts; dropping -cpi would restart from the .tpr and silently "
                "not continue",
                suggestion="continue the run from the directory it wrote"))
        return findings
    if fields.get("integrator") in EM_INTEGRATORS:
        try:
            steps, atoms = int(fields["nsteps"]), int(fields["natoms"])
        except (KeyError, ValueError):
            steps = atoms = 0
        if steps > 0 and atoms > 0:
            findings.append(minimisation_warning(steps, atoms, walltime_min, ctx))
    else:
        length = tpr_run_length_ns(ctx, tpr)
        if length is not None:
            findings.append(throughput_warning(length, walltime_min, ctx))
    return findings


def size_walltime(ctx: ToolContext, stage, inputs: dict[str, Path], layout, cores: int,
                  extend_ps: float | None = None, continuing: bool = False,
                  frames: list | None = None
                  ) -> tuple[int | None, str]:
    """(minutes, why) the run the stage's .tpr carries needs here, an extension only what it
    adds; a frame batch by its template's fixed walltime for each frame."""
    from myrmidon.knowledge.stage import TemplateStore, templates_for

    if extend_ps and "checkpoint" in inputs:
        return mdrun_walltime(ctx, inputs["tpr"], cores, ns=extend_ps / 1000.0)

    if frame_batch(stage):
        fixed = next((t.pricing["walltime_min"] for t in templates_for(
            stage.model_dump(mode="json"), TemplateStore.default())
            if "walltime_min" in t.pricing), 30)
        frames = len(stage.scan.values) if stage.scan is not None else 1
        return int(fixed * frames), f"{fixed:g} min, the template's for each of {frames} frame(s)"
    tpr = inputs.get("tpr")
    return mdrun_walltime(ctx, tpr, cores) if tpr is not None else (None, "no run input")


def build_job(ctx: ToolContext, stage, inputs: dict[str, Path], layout, request):
    """A classical stage as a job: an mdrun, its continuation from a checkpoint, a rerun over
    existing frames, or a batch minimising frames one by one."""
    from myrmidon.engines.gromacs.batch import minimize_frames_job
    from myrmidon.engines.gromacs.common import gmx_bin
    from myrmidon.engines.registry import StageJob
    from myrmidon.execution.backend import JobSpec

    if stage.kind == "minimize" and frame_batch(stage):
        return minimize_frames_job(ctx, stage, inputs, layout, request)
    tpr = inputs["tpr"]
    run_dir = beside(ctx, inputs.get("checkpoint", tpr))
    name = stage.name
    argv = [gmx_bin(ctx), "mdrun", "-s", str(tpr), "-deffnm", name]
    if stage.kind == "single_point":
        run_dir = ctx.workspace.run_dir(ctx.workspace.stage(name), name)
        argv = [gmx_bin(ctx), "mdrun", "-s", str(tpr), "-rerun", str(inputs["trajectory"]),
                "-deffnm", name, "-o", f"{name}.trr", "-e", f"{name}.edr", "-g", f"{name}.log"]
    artifacts = [ArtifactRef.from_path(tpr, "tpr", root=ctx.workspace.root)]
    if "checkpoint" in inputs:
        extended = fresh_path(run_dir / f"{name}_ext.tpr")
        args = ["convert-tpr", "-s", str(tpr), "-o", str(extended)]
        if request.extend_ps:
            args += ["-extend", str(request.extend_ps)]
        else:  # a run stopped at its walltime goes on to the end its .tpr states
            args += ["-until", str(_end_ps(ctx, tpr))]
        held = run_input_held(tpr)
        converted = run_gmx(ctx, args, cwd=run_dir)
        if converted.returncode != 0 or not extended.exists():
            raise ValueError(f"convert-tpr failed (exit {converted.returncode}): "
                             f"{converted.stderr[-400:]}")
        if "nsteps" in held and "dt" in held and int(held["nsteps"]) >= 0:  # the extension
            # carries the run on: its length is the parent's and more (an endless one stays so)
            more = round(request.extend_ps / float(held["dt"])) if request.extend_ps else 0
            write_sidecar(extended, run_input={**held, "sha256": sha256_cached(extended),
                                                "nsteps": str(int(held["nsteps"]) + more)})
        argv = [gmx_bin(ctx), "mdrun", "-s", str(extended), "-cpi", str(inputs["checkpoint"]),
                "-deffnm", name, "-append"]
        artifacts = [ArtifactRef.from_path(extended, "tpr", root=ctx.workspace.root)]
    if layout.cpus_per_task > 1:
        argv += ["-ntomp", str(layout.cpus_per_task)]
    spec = JobSpec(argv=argv, cwd=run_dir, stdout=f"{name}.stdout", stderr=f"{name}.stderr",
                   resources=request.resources())
    return StageJob(
        spec=spec, kind="gromacs", label=f"stage:{name}", artifacts=artifacts,
        summary=f"outputs {name}.* in {ctx.workspace.relpath(run_dir)}")


def _end_ps(ctx: ToolContext, tpr: Path) -> float:
    """The simulated time a .tpr's run ends at."""
    fields = tpr_facts(ctx, tpr)
    return int(fields.get("nsteps", 0)) * float(fields.get("dt", 0))
