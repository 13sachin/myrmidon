"""What a run's input says about the run it will be: grompp's warnings, and whether the
booked walltime can cover the dynamics or the minimisation it carries."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, fresh_path, sha256_cached
from myrmidon.core.evidence import StagePreparation
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.provenance import CALL_INPUTS, ProvenanceEvent
from myrmidon.core.tool import Refused, ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.gromacs.common import run_gmx
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.reading import Reading
from myrmidon.errors import MyrmidonError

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


def gmx_error(proc) -> str:
    """What a GROMACS program that stopped names as the cause: its first error in its own
    words, else its exit status."""
    return first_error(proc.stdout + "\n" + proc.stderr, f"exit {proc.returncode}")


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
                    "GROMACS adds a uniform background charge. " + text,
                    suggestion="system_build on this structure and topology (solvate false "
                    "when it holds its water)",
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
            f"{reach:g} ns, not the run that was asked for",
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
            "unless it converges first",
            suggestion="raise walltime_min",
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

    mdout = fresh_path(cwd / "mdout.mdp")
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
    artifacts = [ArtifactRef.from_path(tpr, "tpr", root=ctx.workspace.root)]
    if mdout.is_file():
        processed = resolve_in_ws(ctx, ctx.workspace.relpath(mdout))
        artifacts.append(ArtifactRef.from_path(processed, "processed_parameters",
                                               root=ctx.workspace.root))
    write_sidecar(tpr, run_input=compiled_facts(tpr, mdout, structure, mdp))
    return Observation(
        ok=True,
        summary=f"Run input written: {ctx.workspace.relpath(tpr)}"
        + (f" ({len(notes)} grompp note(s) attached)" if notes else ""),
        command=command,
        findings=notes,
        artifacts=artifacts,
    )


@dataclass
class ParameterComparison(Reading[dict[str, dict[str, str | bool | None]] | None]):
    """Requested and processed strings, with the comparison method for each key."""

    comparison_methods: dict[str, str] = field(default_factory=dict)


def _decimal(value: str) -> Decimal:
    parsed = Decimal(value)
    if not parsed.is_finite():
        raise ValueError("expected finite number")
    return parsed


def _comparison_value(value: str, kind: str):
    """Interpret a catalogued MDP value without imposing numerical tolerances."""
    if kind == "number":
        return _decimal(value)
    if kind == "integer":
        return int(value)
    if kind == "enumeration":
        return value.casefold()
    if kind == "comma_number_list":
        return [_decimal(part.strip()) for part in value.split(",")]
    if kind.endswith("_list"):
        element_kind = kind.removesuffix("_list")
        return [_comparison_value(part, element_kind) for part in value.split()]
    return value


def parameter_comparison(ctx: ToolContext, event: ProvenanceEvent) -> ParameterComparison:
    """Compare the MDP grompp read and its processed MDP, bound to the preparation's hashes."""
    from myrmidon.engines.gromacs.mdp import parse_mdp
    from myrmidon.knowledge.catalog import installed_version, load

    reading = ParameterComparison(None)
    processed = (event.result.processed_parameters
                 if isinstance(event.result, StagePreparation) else None)
    requested = next((ref for ref in event.inputs if ref.role == "mdp"), None)
    values = {}
    for section, ref in (("processed", processed), ("requested", requested)):
        if ref is None:
            reading.skip(section, "", f"{section} parameters were not recorded")
            return reading
        try:
            path = resolve_in_ws(ctx, ref.path)
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != ref.sha256:
                reading.skip(section, "", "file digest differs from recorded digest",
                             file=ref.path)
                return reading
            values[section] = parse_mdp(content.decode())
        except Refused:
            raise
        except (MyrmidonError, OSError, UnicodeError) as exc:
            reading.skip(section, "", str(exc), file=ref.path)
            return reading
    requested_values, processed_values = values["requested"], values["processed"]
    catalog = load("gromacs", event.engine_versions.get("gromacs")
                   or installed_version(ctx.engines, "gromacs"))
    reading.value = {}
    for key in sorted(requested_values.keys() | processed_values.keys()):
        requested, processed = requested_values.get(key), processed_values.get(key)
        entry = catalog.get(key)
        method = entry.value_kind if entry and entry.value_kind else "uninterpreted_text"
        differs = None
        if requested is not None and processed is not None:
            try:
                differs = (_comparison_value(requested, method)
                           != _comparison_value(processed, method))
            except (ValueError, InvalidOperation):
                # No data lost: retain and compare uninterpreted strings.
                method = "uninterpreted_text"
                differs = requested != processed
        reading.value[key] = {"requested": requested, "processed": processed, "differs": differs}
        reading.comparison_methods[key] = method
    return reading


def compile_stage_run_input(ctx: ToolContext, mdp: Path, files: dict[str, Path], stage_dir: Path,
                            name: str, max_warn: int = 0, system: dict | None = None
                            ) -> Observation | None:
    """A stage's .tpr, one per stage since the output stride is the stage's own. The engine's
    checks of the mdp judge it first, and a blocking one refuses as grompp's own error does.
    With ``system`` (its ``manifest``, and the atoms the stage's restraints hold, or None
    when not checked), the topology grompp preprocessed is held to the manifest atom by atom
    and to those restraints, and what it is to them is written beside the run input. None
    while the stage's structure or topology is not yet there."""
    from myrmidon.engines.gromacs.mdp import (
        density_guided,
        density_map_findings,
        drawn_velocities,
        parse_mdp_file,
        validate_mdp,
    )
    from myrmidon.knowledge.catalog import for_engine, installed_version

    structure, topology = files.get("structure"), files.get("topology")
    if structure is None or topology is None:
        return None
    values = parse_mdp_file(mdp)
    found, _ = validate_mdp(values, for_engine(ctx.engines, "gromacs"),
                            installed_version(ctx.engines, "gromacs"))
    found += density_map_findings(ctx, values, stage_dir)
    if max_warn > 0:
        found.append(Finding(
            id="GROMPP_MAXWARN",
            message=f"max_warn={max_warn} suppresses grompp's own warnings (net charge under PME, "
            "mismatched constraints, ...)"))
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
        return _held_to_manifest(ctx, out, tpr, pp, system, density_guided(values),
                                 drawn_velocities(values))
    return out


def _held_to_manifest(ctx: ToolContext, out: Observation, tpr: Path, pp: Path,
                      system: dict, guided: bool, velocities: dict | None = None
                      ) -> Observation:
    """The compiled run input as its preprocessed topology stands to the system's manifest,
    written beside it (``<tpr>.myrmidon.json``) with whether it applies density-guided
    forces (``density_guided``), how many atoms its restraints hold (``restrained_atoms``)
    and whether it draws fresh velocities and from which seed (``velocities``): a release
    from a density fit is a run input with neither force, drawing from its own seed.
    Refused when its atoms are not the manifest's or its restraints hold other atoms than
    the stage asks."""
    from myrmidon.engines.gromacs.restraints import preprocessed_check

    record, refused = preprocessed_check(pp.read_text(errors="replace"), system["manifest"],
                                         system.get("restrained"))
    record = {"written_by": "stage_prepare", "preprocessed": ctx.workspace.relpath(pp),
              "density_guided": guided, **({"velocities": velocities} if velocities else {}),
              **record}
    sidecar = write_sidecar(tpr, **record)
    out.artifacts.append(ArtifactRef.from_path(sidecar, "provenance", root=ctx.workspace.root))
    if refused:
        code = "RUN_INPUT_LAYOUT" if record["layout"] != "verified" else "RESTRAINT_COVERAGE"
        out.ok = False
        out.summary = f"{tpr.name} is not the stage asked: " + "; ".join(refused)
        out.error = ToolError(code=code, message=refused[0], hint=(
            "stage_prepare the stage again, without a define of your own"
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
    held = {}
    if sidecar.exists():
        text = ""
        try:
            text = sidecar.read_text()
            held = json.loads(text)
            if not isinstance(held, dict):
                raise ValueError("expected a sidecar object")
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot update {sidecar}: {exc}; existing metadata retained; "
                             f"first: {text.splitlines()[0] if text else '(unread)'}") from exc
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


def run_input_held(tpr: Path) -> Reading[dict[str, str]]:
    """Cached compile facts, retaining unread or stale metadata instead of using it."""
    reading: Reading[dict[str, str]] = Reading({})
    side = _sidecar(tpr)
    if not side.exists():
        return reading
    text = ""
    try:
        text = side.read_text()
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("expected a sidecar object")
        if "run_input" not in data:
            return reading
        held = data["run_input"]
        if not isinstance(held, dict):
            raise ValueError("expected a run_input object")
        if held.get("sha256") != sha256_cached(tpr):
            reading.skip("cached run input", json.dumps(held),
                         "run input changed or cached digest is missing", file=str(side))
            return reading
        reading.value = held
    except (OSError, ValueError) as exc:
        reading.skip("cached run input", text.splitlines()[0] if text else str(side),
                     str(exc), file=str(side))
    return reading


def tpr_facts(ctx: ToolContext, tpr) -> Reading[dict[str, str]]:
    """Compile facts or an engine dump, with any failed cache read retained."""
    held = run_input_held(tpr)
    if all(k in held.value for k in TPR_FIELDS):
        return Reading({k: held.value[k] for k in TPR_FIELDS}, held.unread)
    proc = run_gmx(ctx, ["dump", "-s", str(tpr)], cwd=tpr.parent)
    return Reading(dict(_TPR_FIELD_RE.findall(proc.stdout)), held.unread)



def compiled_atom_identity(ctx: ToolContext, tpr: Path) -> Reading[dict | None]:
    """Compiled numeric types and box read by GROMACS, with the source hash and command."""
    from myrmidon.engines.gromacs.parse import parse_tpr_atom_identity

    proc = run_gmx(ctx, ["dump", "-s", str(tpr)], cwd=tpr.parent)
    if proc.returncode:
        result = Reading(None)
        result.skip("compiled atom identity", proc.stderr or proc.stdout,
                    f"gmx dump failed with exit {proc.returncode}", file=str(tpr))
        return result
    result = parse_tpr_atom_identity(proc.stdout)
    if result.value is not None:
        result.value |= {"sha256": sha256_cached(tpr), "command": list(proc.args)}
    return result


def tpr_run_length_ns(ctx: ToolContext, tpr) -> Reading[float | None]:
    """Simulated time in ns, retaining unread fields; negative nsteps means unlimited."""
    facts = tpr_facts(ctx, tpr)
    fields = facts.value
    reading: Reading[float | None] = Reading(None, list(facts.unread))
    invalid = False
    values = {}
    for key, convert in (("nsteps", int), ("dt", float), ("init-step", int)):
        raw = fields.get(key, 0 if key == "init-step" else None)
        try:
            value = convert(raw)
            if not math.isfinite(value):
                raise ValueError("non-finite value")
            values[key] = value
        except (ValueError, TypeError, OverflowError):
            invalid = True
            reading.skip("run length", f"{key} = {raw}", "expected a finite numeric value")
    if not invalid and values["nsteps"] >= 0:
        reading.value = round(max(0, values["nsteps"] - values["init-step"]) * values["dt"]
                              / 1000.0, 6)
    return reading


def beside(ctx: ToolContext, run_input: Path) -> Path:
    """Continue beside an in-study checkpoint, or in the run stage for an external file."""
    root = ctx.workspace.root.resolve()
    return (run_input.parent if run_input.resolve().is_relative_to(root)
            else ctx.workspace.stage("run"))


def _run_atoms(fields: dict) -> Reading[int | None]:
    """Atom count used for pricing, retaining unread data instead of a silent fallback."""
    reading: Reading[int | None] = Reading(None)
    try:
        reading.value = int(fields["natoms"])
    except (KeyError, ValueError, TypeError, OverflowError):
        reading.skip("run atoms", f"natoms = {fields.get('natoms', 'missing')}",
                     "expected an integer")
    return reading


def mdrun_walltime(ctx: ToolContext, tpr, cores: int, ns: float | None = None, *,
                   gpus: int = 0, slowdown: float = 1.0
                   ) -> tuple[int | None, str]:
    """(minutes, why) the run a .tpr carries needs here: a minimisation's fixed walltime
    from the stage templates, a dynamics run's length at the pace this study's runs, then
    this machine's, measured (execution/pace.py); (None, "") when the .tpr says neither."""
    from myrmidon.execution.pace import booked_minutes, read_paces, study_paces, walltime
    from myrmidon.knowledge.methods import TemplateStore

    facts = tpr_facts(ctx, tpr)
    fields = facts.value
    cache_why = "; ".join(f.message for f in facts.findings(str(tpr)))
    if fields.get("integrator") in EM_INTEGRATORS:
        fixed = next((t.pricing["walltime_min"] for t in TemplateStore.default().all()
                      if t.engine == "gromacs" and "energy_minimization" in t.kinds
                      and "walltime_min" in t.pricing), None)
        return (booked_minutes(fixed, 0), f"{fixed:g} min, the walltime for a minimisation"
                + ("; " + cache_why if cache_why else "")) if fixed else (None, cache_why)
    length = tpr_run_length_ns(ctx, tpr) if ns is None else Reading(ns, facts.unread)
    ns = length.value
    atom_reading = _run_atoms(fields)
    atoms = atom_reading.value
    unread = "; ".join(f.message for f in [*length.findings(str(tpr)),
                                            *atom_reading.findings(str(tpr))])
    if not ns:
        return None, unread
    paces, pace_findings = study_paces(ctx.workspace)
    minutes, why, measured = walltime(
        ns=ns, atoms=atoms, cores=cores,
        paces=[*paces, *read_paces(ctx.config.pace_file)],
        compute=ctx.config.compute, booking=True, gpus=gpus, slowdown=slowdown)
    if pace_findings:
        why += "; " + "; ".join(f.message for f in pace_findings)
    if unread:
        why += "; " + unread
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
    from myrmidon.engines.process import TimeoutExpired
    from myrmidon.engines.synthetic import written
    from myrmidon.errors import EngineNotFoundError

    held = written(cpt)  # a simulated run's checkpoint states its outputs beside it
    if held is not None:
        names = held.get("outputs")
        return names if isinstance(names, list) and all(isinstance(n, str) for n in names) else []
    try:
        proc = run_gmx(ctx, ["dump", "-cp", str(cpt)], cwd=cpt.parent, timeout=30)
    except (OSError, TimeoutExpired, EngineNotFoundError):
        # No data lost: No checkpoint names can be verified; CPT_UNREADABLE blocks continuation.
        return []
    return [] if proc.returncode else _CPT_OUTPUT_RE.findall(proc.stdout)


def stage_inputs(ctx: ToolContext, spec, stage, prepared: dict, continuing: bool
                 ) -> tuple[dict, list[Finding]]:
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
        begins = spec.starts_from(stage)
        run = stage_run(ctx.workspace, begins.name) if begins else None
        found = next((a.path for a in (run[0] if run else []) if a.role == "trajectory"), None)
        if found:
            out["trajectory"] = found
    if frame_batch(stage):
        for kind in ("topology", "structure", "index"):
            named = next((f.path for f in spec.system.files if f.kind == kind), None)
            if kind == "topology" and stage.parameters_from:  # the parameter set it runs on
                named = stage_parameters(ctx.workspace, spec, stage)[0]
            if named and kind not in prepared:
                out[kind] = named
    return out, []


def frame_batch(stage) -> bool:
    """Whether a classical stage works over frames that exist: a single point recomputes each,
    a minimisation with a scan of frames minimises each."""
    return stage.kind == "single_point_calculation" or (
        stage.kind == "energy_minimization" and stage.scan is not None
        and stage.scan.parameter == "frames")


def _frames_in(structure: Path, trajectory: Path) -> Reading[int | None]:
    """Trajectory frame count and any failure reading it against this structure."""
    import MDAnalysis as mda

    reading: Reading[int | None] = Reading(None)
    try:
        for path in (structure, trajectory):
            if not path.exists():
                raise FileNotFoundError(f"input file does not exist: {path}")
        with mda.Universe(str(structure), str(trajectory)).trajectory as frames:
            reading.value = len(frames)
    except (OSError, ValueError) as exc:
        reading.skip("trajectory frames", f"{structure} + {trajectory}", str(exc))
    return reading


def _minimisation_size(fields: dict) -> Reading[tuple[int, int] | None]:
    """Steps and atoms used for the minimisation warning, or why they are unknown."""
    reading: Reading[tuple[int, int] | None] = Reading(None)
    values = []
    for key in ("nsteps", "natoms"):
        try:
            values.append(int(fields[key]))
        except (KeyError, ValueError, TypeError, OverflowError):
            reading.skip("minimisation size", f"{key} = {fields.get(key, 'missing')}",
                         "expected an integer")
    if not reading.unread:
        reading.value = values[0], values[1]
    return reading


def job_findings(ctx: ToolContext, stage, inputs: dict[str, Path], walltime_min: int,
                 extend_ps: float | None = None, continuing: bool = False,
                 rules=()) -> list[Finding]:
    """What stops a classical run or is worth saying of it: the input it must have, whether the
    booked walltime can cover what its .tpr carries, a checkpoint that does not name this run's
    files, a coupled .tpr rerun as if it were classical, frames past a trajectory's end."""
    findings: list[Finding] = []
    if frame_batch(stage) and "trajectory" not in inputs:
        return [Precondition(
            id="STAGE_NO_FRAMES",
            message=f"stage {stage.name} works over frames, and no collected run it starts from "
            "wrote a trajectory",
            suggestion="inputs {trajectory: <path>}, or run the stage it starts from first")]
    if stage.kind == "energy_minimization" and frame_batch(stage):
        if "structure" in inputs:
            reading = _frames_in(inputs["structure"], inputs["trajectory"])
            total = reading.value
            findings.extend(reading.findings(ctx.workspace.relpath(inputs["trajectory"])))
            past = [f for f in stage.scan.values
                    if total is not None and not 0 <= int(f) < total]
            if past:
                findings.append(Precondition(
                    id="STAGE_FRAMES_OUT_OF_RANGE",
                    message=f"frame index out of range {past}: the trajectory has {total} frames",
                    suggestion="the trajectory that holds the scan's frames, or a revised scan",
                    needs=["inputs"]))
        return findings
    tpr = inputs.get("tpr")
    if tpr is None:
        return [Precondition(
            id="STAGE_NOT_PREPARED",
            message=f"stage {stage.name} has no compiled run input",
            suggestion=f"stage_prepare stage={stage.name}")]
    facts = tpr_facts(ctx, tpr)
    fields = facts.value
    findings.extend(facts.findings(ctx.workspace.relpath(tpr)))
    if stage.kind == "single_point_calculation":
        if fields.get("integrator") == "mimic":
            findings.append(Precondition(
                id="RERUN_TPR_COUPLED",
                message=f"{tpr.name} is a coupled run input: a classical rerun evaluates the MM "
                "side alone and drops the QM region's electrostatics",
                suggestion="a classical stage's run input (single_point_calculation, regime "
                "mm)"))
        return findings
    if "checkpoint" in inputs:
        names = checkpoint_output_names(ctx, inputs["checkpoint"])
        where = beside(ctx, inputs["checkpoint"])
        wrong = [n for n in names if Path(n).stem != stage.name
                 or (where / n).parent.resolve() != where.resolve()]
        filenames = [Path(n).name for n in names]
        if extend_ps:
            findings.append(throughput_warning(extend_ps / 1000.0, walltime_min, ctx))
        if not names or len(set(filenames)) != len(filenames) or not any(
                n.endswith(".log") for n in filenames):
            findings.append(Precondition(
                id="CPT_UNREADABLE",
                message=f"{inputs['checkpoint'].name} has no unambiguous checkpoint output list",
                suggestion="use the checkpoint and files recorded for the run being continued"))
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
        reading = _minimisation_size(fields)
        findings.extend(reading.findings(ctx.workspace.relpath(tpr)))
        if reading.value is not None:
            steps, atoms = reading.value
            if steps > 0 and atoms > 0:
                findings.append(minimisation_warning(steps, atoms, walltime_min, ctx))
    else:
        findings.extend(_run_atoms(fields).findings(ctx.workspace.relpath(tpr)))
        length = tpr_run_length_ns(ctx, tpr)
        findings.extend(f for f in length.findings(ctx.workspace.relpath(tpr)) if f not in findings)
        if length.value is not None:
            findings.append(throughput_warning(length.value, walltime_min, ctx))
    return findings


def size_walltime(ctx: ToolContext, stage, inputs: dict[str, Path], layout, cores: int,
                  extend_ps: float | None = None, continuing: bool = False,
                  frames: list | None = None
                  ) -> tuple[int | None, str]:
    """(minutes, why) the run the stage's .tpr carries needs here, an extension only what it
    adds; a frame batch by its template's fixed walltime for each frame."""
    from myrmidon.knowledge.methods import TemplateStore, templates_for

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


def _stage_input(root: Path, source: Path, target: Path, role: str) -> ArtifactRef:
    """Keep the exact bytes supplied to this attempt, checked against the submission."""
    try:
        with source.open("rb") as old, target.open("xb") as new:
            shutil.copyfileobj(old, new)
        artifact = ArtifactRef.from_path(target, role, root=root)
        original = next((a for a in CALL_INPUTS.get() or () if a.role == f"inputs.{role}"), None)
        if original is not None and original.sha256 != artifact.sha256:
            raise ValueError(f"{source} changed during staging")
    except (OSError, ValueError) as exc:
        raise Refused([Precondition(
            id="RECEIPT_INPUT_CHANGED", message=f"cannot stage {source}: {exc}",
            suggestion="verify the stage inputs before submitting again")]) from exc
    return artifact


def build_job(ctx: ToolContext, stage, inputs: dict[str, Path], layout, request):
    """A classical stage as a job: an mdrun, its continuation from a checkpoint, a rerun over
    existing frames, or a batch minimising frames one by one."""
    from myrmidon.engines.gromacs.batch import minimize_frames_job
    from myrmidon.engines.gromacs.common import gmx_bin
    from myrmidon.engines.registry import StageJob
    from myrmidon.execution.backend import JobSpec

    if stage.kind == "energy_minimization" and frame_batch(stage):
        return minimize_frames_job(ctx, stage, inputs, layout, request)
    tpr = inputs["tpr"]
    ws = ctx.workspace
    name = stage.name
    receipt_inputs = []
    findings = []
    if "checkpoint" in inputs:
        # Appending requires the files named in the checkpoint, in their original directory.
        run_dir = beside(ctx, inputs["checkpoint"])
        extended = fresh_path(run_dir / f"{name}_ext.tpr")
        args = ["convert-tpr", "-s", str(tpr), "-o", str(extended)]
        if request.extend_ps:
            args += ["-extend", str(request.extend_ps)]
        else:  # a run stopped at its walltime goes on to the end its .tpr states
            end = _end_ps(ctx, tpr)
            args += ["-until", str(end.value)]
            findings.extend(end.findings(str(tpr)))
        cached = run_input_held(tpr)
        held = cached.value
        findings.extend(f for f in cached.findings(str(tpr)) if f not in findings)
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
        artifacts = [ArtifactRef.from_path(extended, "tpr", root=ws.root)]
    else:
        run_dir = ws.run_dir(ws.stage(name), name)
        launch = run_dir / tpr.name
        artifacts = [_stage_input(ws.root, tpr, launch, "tpr")]
        if _sidecar(tpr).is_file():
            artifacts.append(_stage_input(ws.root, _sidecar(tpr), _sidecar(launch), "provenance"))
        if ctx.recovery is not None:
            receipt_inputs = [str(ws.root / a.path) for a in artifacts]
        else:
            # Keep the original receipt basenames and digests for interrupted reservations.
            # The executor adds the companions it places beside the run input.
            receipt_inputs = [str(launch)]
            for ref in CALL_INPUTS.get() or ():
                if ref.role != "inputs.tpr" and not ref.role.startswith("inputs.companion:"):
                    receipt_inputs.append(str(ws.root / ref.path))
        argv = [gmx_bin(ctx), "mdrun", "-s", str(launch), "-deffnm", name]
        if stage.kind == "single_point_calculation":
            trajectory = inputs["trajectory"]
            if ctx.recovery is not None:
                # A replacement binds every command input to its own directory.
                staged = run_dir / f"rerun-input{trajectory.suffix}"
                artifacts.append(_stage_input(ws.root, trajectory, staged, "trajectory"))
                trajectory = staged
            if str(trajectory) not in receipt_inputs:
                receipt_inputs.append(str(trajectory))
            argv += ["-rerun", str(trajectory), "-o", f"{name}.trr", "-e", f"{name}.edr",
                     "-g", f"{name}.log"]
    resources = request.resources()
    if layout.cpus_per_task > 1 or resources.gpus:
        argv += ["-ntomp", str(layout.cpus_per_task)]
    if resources.gpu:
        for option, target in resources.gpu.offload.items():
            argv += [f"-{option}", target]
        if layout.ntasks > 1 and resources.gpu.offload.get("pme") == "gpu":
            # GROMACS requires an explicit PME rank count for multi-rank GPU PME.
            argv += ["-npme", "1"]
    spec = JobSpec(argv=argv, cwd=run_dir, stdout=f"{name}.stdout", stderr=f"{name}.stderr",
                   resources=resources, receipt_inputs=receipt_inputs,
                   env={"OMP_NUM_THREADS": str(layout.cpus_per_task)})
    return StageJob(
        spec=spec, kind="gromacs", label=f"stage:{name}", artifacts=artifacts, findings=findings,
        summary=f"outputs {name}.* in {ctx.workspace.relpath(run_dir)}")


def _end_ps(ctx: ToolContext, tpr: Path) -> Reading[float]:
    """The simulated time a .tpr's run ends at."""
    facts = tpr_facts(ctx, tpr)
    return Reading(int(facts.value.get("nsteps", 0)) * float(facts.value.get("dt", 0)),
                   facts.unread)
