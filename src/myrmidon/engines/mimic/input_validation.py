"""CPMD input preconditions and restart evidence."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.inputs import require_input, resolve_in_ws
from myrmidon.engines.mimic.cpmd_deck import value_line
from myrmidon.engines.mimic.cpmd_input import (
    cpmd_findings,
    parse_cpmd,
    reference_pace,
)
from myrmidon.engines.mimic.launch import (
    GEOMETRY_NAME,
)
from myrmidon.engines.mimic.pp_library import (
    L_LETTERS,
    lval,
    pseudopotential_metadata,
    read_potential,
)
from myrmidon.engines.mimic.pp_runtime import PPLookup, launch_lookup
from myrmidon.engines.mimic.pseudopotentials import Accepted, Plan, check_row, xc_accepted
from myrmidon.engines.mimic.system import pp_findings
from myrmidon.engines.reading import Reading
from myrmidon.knowledge.catalog import for_engine


def coupled_findings(ctx: ToolContext, cpmd_input: str, tpr: str, restart_from: str | None,
                     geometry_from: str | None, *, pp_lookup: PPLookup | None = None,
                     rules: Sequence = ()) -> tuple[list[Finding], list[str]]:
    """What stops a coupled run before it is booked, and what is worth saying of it; a
    potential's functional the researcher's lock ``rules`` accept is not refused."""
    warnings: list[Finding] = []
    checked = ["input_files", "cpmd_engine", "cpmd_sections", "charge_multiplicity", "qm_cell"]

    cpmd_info = ctx.engines.get("cpmd")
    if cpmd_info is None or not cpmd_info.available:
        warnings.append(
            Precondition(
                id="CPMD_UNAVAILABLE",
                message="CPMD is not available on this machine"
                + (f" — {cpmd_info.hint}" if cpmd_info else ""),
                suggestion="the cpmd binary in the machine config (myrmidon doctor)",
            )
        )

    inp, missing = require_input(ctx, "cpmd_input", cpmd_input, "INPUT_MISSING_CPMD",
                                 f"cpmd input not found: {cpmd_input}")
    if missing:
        warnings.append(missing)
        return warnings, checked
    _, missing = require_input(ctx, "tpr", tpr, message=f"tpr not found: {tpr}")
    if missing:
        warnings.append(missing)

    sections = parse_cpmd(inp.read_text())
    warnings.extend(cpmd_findings(sections, for_engine(ctx.engines, "cpmd"),
                                  restart_from, source=cpmd_input))
    if not missing:
        checked.append("reference_pace")
        warnings.extend(reference_pace_findings(ctx, sections, resolve_in_ws(ctx, tpr)))
    lookup = Reading(pp_lookup) if pp_lookup is not None else launch_lookup(ctx, inp.parent)
    warnings.extend(lookup.findings(str(inp)))
    library = lookup.value.library
    if library is not None and not library.is_absolute():
        library = inp.parent / library
    environment = {"CPMD_PP_LIBRARY_PATH": str(library)} if library is not None else {}
    uncovered, ran = pp_findings(sections, inp.parent, environment)
    if ran:
        checked.append("pseudopotentials")
        warnings.extend(uncovered)
        warnings.extend(deck_findings(sections, inp.parent, library, xc_accepted(
            list(rules))))
    warnings.extend(_chemistry_findings(ctx, inp, sections))
    checked.extend(("restart_available", "geometry_available"))
    warnings.extend(_restart_findings(ctx, sections, restart_from, geometry_from))

    return warnings, checked


def reference_pace_findings(ctx: ToolContext, sections: dict, tpr: Path) -> list[Finding]:
    """A run that writes reference forces against the frames its partner writes. CPMD writes
    a reference at every pace-th step (``MOD(nfi-1, fm_pace) == 0``, md_driver.mod.F90) and a
    fit pairs reference i with trajectory frame i by index, so the partner's position frames
    must fall on the same steps, and force frames, if any, with them: a trajectory frame
    written between two references shifts every pairing after it onto another
    configuration."""
    from myrmidon.engines.mimic.job import partner_engine

    pace = reference_pace(sections)
    if pace is None or not tpr.is_file():
        return []
    facts = partner_engine().facts(ctx, tpr)
    frames, forces = facts.value.position_steps, facts.value.force_steps
    if frames is None:
        return [Finding(
            id="FM_PACE_UNREAD", message=f"{tpr.name} carries no record of its compile's "
            f"nstxout, so whether its frames fall on the steps the reference forces are "
            f"written at (every {pace}) is not checked",
            suggestion="stage_prepare the stage, which records it"), *facts.findings(str(tpr))]
    if frames == pace and forces in (0, pace, None):
        return []
    return [Precondition(
        id="FM_PACE_MISMATCH",
        message=f"the reference forces are written every {pace} step(s), and {tpr.name} "
        f"writes positions every {frames} and forces every {forces}: a fit pairing them by "
        "frame index would pair different configurations",
        suggestion=f"set nstxout to {pace} and nstfout to 0 or {pace} in the stage's "
        "overrides, then stage_prepare it again")]


def _reviewed(sidecar: Path) -> Reading[bool]:
    """Whether a sidecar records a spin review, with failures distinct from no record."""
    import json

    from myrmidon.engines.mimic.partition_record import PARTITION_TOOL

    reading = Reading(False)
    if not sidecar.exists():
        return reading
    text = ""
    try:
        text = sidecar.read_text()
        record = json.loads(text)
        if not isinstance(record, dict):
            raise ValueError("expected a spin review object")
        reading.value = record.get("written_by") != PARTITION_TOOL
    except (OSError, ValueError) as exc:
        reading.skip("spin review", text.splitlines()[0] if text else str(sidecar), str(exc))
    return reading


def restart_as_recorded(ctx: ToolContext, restart, given: str) -> list[Finding]:
    """The blocking finding when the restart a continuation names is not the file the
    ledger recorded under that path. A continuation is the continuation of a recorded run
    only while its restart hashes to what that run's collection recorded; a file replaced
    since — by another run writing into the same directory, or by hand — makes a chain the
    ledger cannot vouch for. A path no call ever produced has nothing to compare against
    and passes: the ledger records it as this call's input."""
    from myrmidon.core.artifacts import sha256_cached

    recorded = ctx.workspace.ledger.last_output(ctx.workspace.relpath(restart))
    if recorded is None:
        return []
    now = sha256_cached(restart)
    if now == recorded.sha256:
        return []
    return [Precondition(
        id="RESTART_NOT_AS_RECORDED",
        message=f"{given} is not the file the ledger recorded at that path: it hashes to "
                f"{now[:12]}…, the run that produced it recorded {recorded.sha256[:12]}…. "
                "A continuation from it would not continue the run the ledger shows.",
        suggestion="the `restart` artifact job_status returned for the run to continue",
    )]


def coupled_geometry(ctx: ToolContext, geometry_from: str | None, restart_from: str | None):
    """The GEOMETRY file a ``RESTART ... GEOFILE`` run reads its coordinates from: the one
    named, else the one the previous segment wrote beside the restart it continues from;
    None when there is none. CPMD stops in GEOFILE without it (real CPMD 4.3, coupled)."""
    if geometry_from:
        return resolve_in_ws(ctx, geometry_from)
    if restart_from:
        beside = resolve_in_ws(ctx, restart_from).parent / GEOMETRY_NAME
        if beside.is_file():
            return beside
    return None


def _chemistry_findings(ctx: ToolContext, inp: Path,
                        sections: dict[str, list[str]]) -> list[Finding]:
    """Required coupling syntax and explicit charge/spin review."""
    warnings: list[Finding] = []
    if "MIMIC" not in sections:
        warnings.append(
            Precondition(
                id="CPMD_NO_MIMIC_SECTION",
                message="input has no &MIMIC section — not a MiMiC run input",
                suggestion="stage_prepare the coupled stage, which writes its input",
            )
        )
    else:
        if value_line(sections, "MIMIC", "PATHS") is None:
            warnings.append(
                Precondition(
                    id="MIMIC_PATHS_MISSING",
                    message="&MIMIC has no PATHS — the coupled programs cannot find "
                    "each other",
                    suggestion="stage_prepare the coupled stage, which writes its input",
                )
            )
    if value_line(sections, "SYSTEM", "CHARGE") is None:
        warnings.append(
            Precondition(
                id="QM_CHARGE_MISSING",
                message="&SYSTEM has no CHARGE",
                suggestion="stage_prepare the stage",
            )
        )
    multiplicity = value_line(sections, "SYSTEM", "MULTIPLICITY")
    sidecar = inp.with_name(inp.name + ".myrmidon.json")
    review = _reviewed(sidecar) if multiplicity is None else Reading(True)
    warnings.extend(review.findings(ctx.workspace.relpath(sidecar)))
    if not review.value:
        warnings.append(
            Precondition(
                id="QM_MULTIPLICITY_UNCONFIRMED",
                message="the input states no multiplicity (closed-shell runs carry it in the "
                ".myrmidon.json sidecar, open-shell runs in &SYSTEM)",
                suggestion="stage_prepare the stage",
            )
        )
    return warnings


def _restart_findings(ctx: ToolContext, sections: dict[str, list[str]],
                      restart_from: str | None, geometry_from: str | None) -> list[Finding]:
    """Files required by the input's restart instructions."""
    warnings: list[Finding] = []
    wants_restart = any(
        line.strip().upper().startswith("RESTART") for line in sections.get("CPMD", [])
    )
    if wants_restart and not restart_from:
        warnings.append(
            Precondition(
                id="CPMD_RESTART_FILE_MISSING",
                message="the run input asks to RESTART, and there is no restart to read: "
                "CPMD reads the wavefunction from the file LATEST names in the working "
                "directory and stops in ZHRWF with FILE NOT FOUND when it is not there.",
                suggestion="inputs {restart: <path>}, or collect the run the stage starts from",
            )
        )
    if restart_from:
        restart, missing = require_input(ctx, "restart_from", restart_from,
                                         "INPUT_MISSING_RESTART",
                                         f"restart file not found: {restart_from}")
        if missing:
            warnings.append(missing)
        else:
            warnings.extend(restart_as_recorded(ctx, restart, restart_from))

    wants_geofile = any(
        line.strip().upper().startswith("RESTART") and "GEOFILE" in line.upper()
        for line in sections.get("CPMD", [])
    )
    if geometry_from:
        _, missing = require_input(ctx, "geometry_from", geometry_from,
                                   "INPUT_MISSING_GEOMETRY",
                                   f"geometry file not found: {geometry_from}")
        if missing:
            warnings.append(missing)
    elif wants_geofile and coupled_geometry(ctx, geometry_from, restart_from) is None:
        warnings.append(
            Precondition(
                id="CPMD_GEOFILE_WITHOUT_GEOMETRY",
                message="the run input's RESTART line has GEOFILE, so CPMD reads the ions' "
                "coordinates from a GEOMETRY file in the working directory, and none was "
                "named nor a GEOMETRY found beside the restart: CPMD "
                "stops in GEOFILE with DO NOT READ OLD COORDINATES.",
                suggestion="name the geometry to read: snapshot=<a snapshot_select geometry>",
            )
        )

    return warnings


def _lread(line: str) -> str | None:
    """A species' LMAX as CPMD's ``lread`` reads it, case and all: the one character right
    after ``LMAX``'s ``=`` (``LMAX = P`` reads a space), else a leading integer; None when
    CPMD reads no channel from it."""
    if "LMAX" in line:
        at = line.find("=", line.find("LMAX"))
        letter = line[at + 1:at + 2] if at >= 0 else ""
        return letter if lval(letter) is not None else None
    first = line.split()[:1]
    return (L_LETTERS[int(first[0])] if first and first[0].isdigit()
            and int(first[0]) < len(L_LETTERS) else None)


def deck_findings(sections: dict[str, list[str]], run_dir: Path | None, library: Path | None,
                  accepted: Accepted) -> list[Finding]:
    """Each &ATOMS species of a deck checked as a plan's row is: an LMAX CPMD reads a channel
    from, within the file's columns, and, under the XC driver, its XC against the deck's own
    FUNCTIONAL."""
    from myrmidon.engines.mimic.cpmd_deck import atoms_species, has_keyword, keyword_value

    functional = keyword_value(sections, "&DFT/FUNCTIONAL")
    driver = has_keyword(sections, "DFT", "XC_DRIVER")
    plan = Plan()
    lines = [line for line in atoms_species(sections) if line.split("#", 1)[0].strip()]
    for line, below in zip(lines, [*lines[1:], ""][:len(lines)], strict=True):
        tokens = line.strip()[1:].split() if line.lstrip().startswith("*") else []
        found = (pseudopotential_metadata(tokens[0], run_dir, library=library, environ={})
                 if tokens else Reading(None))
        record = read_potential(Path(found.value["path"])).value if found.value else None
        if record is not None:
            check_row(plan, str(record["atomic_number"]), tokens[0], record, _lread(below),
                      " ".join(functional.split()) if functional and driver else None, accepted)
    return plan.refusals
