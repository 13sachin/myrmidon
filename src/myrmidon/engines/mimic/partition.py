"""A system partitioned into its QM region and the rest, in one call: prepqm writes the
system's CPMD input and the QM atoms' index group, with the selection commands beside
them, and a sidecar states what the selection decides: the
charge the selected atoms' topology charges sum to, the spin multiplicity and electron count
that charge leaves, and the elements the engine guessed for atom types the topology gives no
atomic number for. Which atoms are quantum is the researcher's; everything else is read and
said.

prepqm reads the system's topology in the one form MiMiCPy requires: MiMiCPy reads each
``[ atoms ]`` residue number with ``int()`` (``mimicpy/topology/itp.py``, the ``[ atoms ]``
reader), where GROMACS keeps a deposit's insertion code (``184A``) and runs on it. When the
system's topology holds such a number, prepqm reads a copy whose residue column alone is
renumbered, compared with the topology field for field first; atom order is unchanged, so
every atom index the study uses names the same atom in both."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, fresh_path, sha256_file
from myrmidon.core.contracts import declare_identity
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import ToolContext, precheck
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines import process
from myrmidon.engines.facts import system_manifest
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.mimic.cpmd_input import get_keyword, parse_cpmd, qm_geometry
from myrmidon.engines.mimic.qm_region import (
    SELECTION_FILE,
    element_guess_findings,
    guessed_elements,
    mimicpy_bin,
    prepqm_argv,
    raw_selections,
    region_chemistry,
    rejected_commands,
    rounded_charge,
    unknown_commands,
)
from myrmidon.engines.mimic.system import pp_findings, qm_pseudopotentials
from myrmidon.engines.reading import Reading
from myrmidon.text import tail

#: the tool whose call is the partition, as the ledger records it
PARTITION_TOOL = "qm_region"
#: the adapter could not derive the form of the system its engine needs: Myrmidon's fault
HARNESS_CONVERSION_FAILED = "HARNESS_CONVERSION_FAILED"
#: the copy prepqm reads when the system's topology holds a residue number MiMiCPy cannot
#: read, written beside the partition
DERIVED_TOPOLOGY = "prepqm_topology.top"

_SECTION = re.compile(r"^\s*\[\s*(\w+)\s*\]")
# an [ atoms ] row up to its residue number: nr, type, the space before resnr, resnr, the rest
_RESIDUE_FIELD = re.compile(r"^(\s*\S+\s+\S+)(\s+)(\S+)(.*)$", re.S)

#: which atoms are quantum is a system's identity; a partition writes the system's CPMD input
#: and index anew for the stage it was made for
declare_identity("qm_selection", replaced_by=PARTITION_TOOL)


def prepare_partition(ctx, mandate, stage, structure: str | None, topology: str | None,
                      resolve_components) -> tuple[dict, list[ArtifactRef]] | None:
    """The partition call and files prepared for it, or None when its selection still holds.

    resolve_components reads names against the study's pinned selections and manifest;
    the engine compares their commands and the input hashes to its previous partition.
    """
    region = stage.qm_region
    if region is None or region.charge is None or stage.regime == "mm" or not structure:
        return None  # a region with no charge is refused before anything is partitioned
    begins = mandate.method.starts_from(stage)
    if begins is not None and begins.regime != "mm" and begins.name != stage.name:
        return None
    ws = ctx.workspace
    if not topology or not ws.resolve(structure).is_file():
        return None
    made = [ev for ev in ws.ledger.events()
            if ev.tool == PARTITION_TOOL and ev.ok and ev.kind == "call"]
    if not made and any(f.kind == "qm_selection" for f in mandate.system.files):
        return None
    padding, table = region_settings(mandate, stage)
    wanted = resolve_components(list(region.components))
    latest = next((ev for ev in reversed(made) if ev.params.get("stage") == stage.name),
                  made[-1] if made else None)
    if latest is not None:
        given = latest.params.get("selections")
        if given != resolve_components(latest.params.get("components") or []):
            return None  # commands of the researcher's own: read as they are
        read = {i.role: i for i in latest.inputs}
        stated = region.padding_nm
        if (given == wanted and (not stated or latest.params.get("padding_nm") == stated)
                and read.get("coords") and read["coords"].sha256
                == sha256_file(ws.resolve(structure))
                and read.get("topology") and read["topology"].sha256
                == sha256_file(ws.resolve(topology))):
            return None
    call = {"topology": topology, "coords": structure,
            "components": region.model_dump(mode="json")["components"],
            "stage": stage.name, **({"padding_nm": padding} if padding else {})}
    artifacts = []
    if table:
        path = fresh_path(ws.stage(stage.name) / "pp_info.dat")
        path.write_text(table)
        call["pp_info"] = ws.relpath(path)
        artifacts.append(ArtifactRef.from_path(path, "pp_info", root=ws.root))
    return call, artifacts


def region_settings(mandate, stage) -> tuple[float | None, str]:
    """(the padding in nm, prepqm's pseudopotential table) a stage's region is partitioned
    with: the stage's padding, else its QM method's; the method's pseudopotentials."""
    from myrmidon.knowledge.methods import MethodStore, methods_for

    qm = {name: value for name, (value, _) in methods_for(
        mandate, MethodStore.default(), None).values.get("qm", {}).items()}
    region = stage.qm_region
    return (region.padding_nm if region and region.padding_nm else qm.get("qm_cell_padding_nm"),
            pp_table(qm))


def pp_table(qm: dict) -> str:
    """The pseudopotential table prepqm reads (``-pp``: element, file, boundary file, the
    nonlocal type, LMAX, LOC), from a QM method's pseudopotential family and each element's
    channels; empty when the method names neither."""
    family, lmax = qm.get("pseudopotentials"), qm.get("pseudopotential_lmax") or {}
    if not family or not lmax:
        return ""
    return "".join(f"{el} {el}_{family} - KLEINMAN-BYLANDER {channel} -\n"
                   for el, channel in lmax.items())


def atom_selections(spans: list[tuple[int, int]]) -> list[str]:
    """The prepqm commands that add exactly these atoms, by their 1-based ids in MiMiCPy's
    selection grammar (mimicpy/topology/mpt.py: ``id``, ``is``, ``>=``, ``<=``, ``and``):
    one command per span, which the caller gives disjoint: prepqm takes an atom added twice
    into the region twice."""
    out = []
    for a, b in spans:
        out.append(f"add id is {a}" if a == b else f"add id >= {a} and id <= {b}")
    return out


def _read_chemistry(path: Path) -> Reading[dict]:
    """A recorded selection's chemistry, including evidence if it cannot be read."""
    reading: Reading[dict] = Reading({})
    text = ""
    try:
        text = path.read_text()
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("expected a chemistry object")
        reading.value = value
    except (OSError, ValueError) as exc:
        reading.skip("region chemistry", text.splitlines()[0] if text else str(path), str(exc))
    return reading


def open_chemistry(ws, stages: list, decisions: list, selected_for: str | None = None
                   ) -> tuple[list[str], list[Finding]]:
    """What the latest QM selection (for a stage, if named) left open of the region's chemistry
    and no stage or decision settles: a charge whose atoms sum to no integer is the researcher's
    unless they locked it, a multiplicity the electrons do not decide unless a stage states it."""
    from myrmidon.core.lineage import latest_outputs

    regions = [s.qm_region for s in stages if s.qm_region is not None]
    side = latest_outputs(ws, PARTITION_TOOL, selected_for).get("provenance")
    if not regions or side is None:
        return [], []
    reading = _read_chemistry(ws.resolve(side))
    if reading.unread:
        return [], reading.findings(side)
    left = reading.value
    questions = []
    from myrmidon.core.mandate import charge_lock

    # a lock settles the charge of the stage it names, and no other stage's
    named = [selected_for] if selected_for else [s.name for s in stages]
    decided = any(charge_lock(decisions, n) is not None for n in named)
    if left.get("charge") is None and not decided:
        questions.append("What is the QM region's net charge? (the selected atoms' topology "
                         "charges sum to no integer: say what the selection cuts)")
    if left.get("multiplicity") is None and any(r.multiplicity is None for r in regions):
        questions.append(f"What is the QM region's spin multiplicity? ({left.get('spin_why')})")
    return questions, []


def _gate(params) -> list[Finding]:
    """Refuse a selection command prepqm does not have, before it runs: it would skip the
    command and write the region the others make, exit 0."""
    unknown = unknown_commands(params.selections)
    if not unknown:
        return []
    return [Precondition(
        id="QM_SELECTION_COMMAND_UNKNOWN",
        message=f"prepqm has no command for {unknown}: it would skip "
        f"{'it' if len(unknown) == 1 else 'them'} and write the region the other commands "
        "make. Its commands are 'add SEL', 'add-bound SEL', 'delete SEL' and 'clear'.",
        suggestion="'delete SEL' removes atoms; each command is one verb and one selection",
    )]


def mimicpy_error(stdout: str, stderr: str, otherwise: str) -> str:
    """What a MiMiCPy command that stopped names as the cause: the Python error it raised,
    else the last line it printed (it prints its own errors on stdout, then exits), else
    ``otherwise``."""
    raised = "Traceback" in stderr
    # its prompt ("> ") leads every line it answers a selection command with
    lines = [said for ln in (stderr if raised else stdout).splitlines()
             if (said := ln.strip().lstrip("> ")) and not ln.startswith("=====>")]
    return lines[-1] if lines else otherwise


def _kept_log(ctx, stage: Path, argv: list[str], stdout: str, stderr: str) -> dict:
    """What an engine printed, kept in ``stage`` and named: the fields a failed call carries
    so its cause can be read in full."""
    log = fresh_path(stage / "prepqm.log")
    log.write_text(f"$ {' '.join(argv)}\n--- stdout\n{stdout}\n--- stderr\n{stderr}\n")
    return {"log": ctx.workspace.relpath(log),
            "artifacts": [ArtifactRef.from_path(log, "log", root=ctx.workspace.root)]}


def _refused(ctx, params, argv, proc, inp, ndx) -> Observation | None:
    """Why the files prepqm left are not the region asked for; None when they are."""
    rejected = rejected_commands(proc.stdout, params.selections)
    if rejected:  # the files exist, and hold the region of the commands it did not skip
        return refused(
            [Precondition(
                id="QM_SELECTION_REJECTED",
                message="; ".join(f"{cmd!r}: {msg}" for cmd, msg in rejected),
                suggestion="fix those commands and select again; a selection that matched "
                "nothing names atoms this topology does not have",
            )],
            summary=f"prepqm skipped {len(rejected)} of {len(params.selections)} selection "
            "command(s); the region it wrote is not the one asked for",
            command=argv,
            log_tail=tail(proc.stdout, 40),
            selections=params.selections,
        )
    # mimicpy can exit 0 after an internal failure, an empty region among them: judge by the
    # artifacts, not the exit code
    if proc.returncode != 0 or not inp.exists() or not ndx.exists():
        return failed(
            "MIMICPY_PREPQM_FAILED",
            mimicpy_error(proc.stdout, proc.stderr, f"exit {proc.returncode}"),
            summary=f"mimicpy prepqm failed (exit {proc.returncode}; cpmd.inp "
            f"{'written' if inp.exists() else 'missing'}, index.ndx "
            f"{'written' if ndx.exists() else 'missing'})",
            command=argv,
            log_tail=tail(proc.stderr + "\n" + proc.stdout, 40),
            selections=params.selections,
            **_kept_log(ctx, inp.parent, argv, proc.stdout, proc.stderr),
        )
    return None


class ConversionFailed(Exception):
    """The adapter could not derive the topology prepqm needs; its message is the cause."""


def _is_integer(token: str) -> bool:
    try:
        int(token)
    except ValueError:  # No data lost: that int() cannot read it is the answer asked for
        return False
    return True


def _atom_rows(lines: list[str]) -> list[list[int]]:
    """The indices of the data rows of each ``[ atoms ]`` section, in order: a row with at
    least a number, type, residue number and residue name."""
    sections: list[list[int]] = []
    current: list[int] | None = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            continue
        body = line.split(";", 1)[0]
        section = _SECTION.match(body)
        if section:
            current = [] if section.group(1) == "atoms" else None
            if current is not None:
                sections.append(current)
        elif current is not None and len(body.split()) >= 4:
            current.append(i)
    return sections


def _renumbered(line: str, number: int) -> str:
    """``line`` with its residue number ``number``, right-aligned where the old one ended."""
    head, gap, old, rest = _RESIDUE_FIELD.match(line).groups()
    new = str(number)
    return head + " " * max(1, len(gap) + len(old) - len(new)) + new + rest


def residue_numbered(text: str) -> str | None:
    """``text`` with the residue column of each ``[ atoms ]`` section that holds a residue
    number MiMiCPy cannot read as an integer numbered 1, 2, … in atom order, a new number
    wherever the (residue number, residue name) label changes, as grompp tells residues
    apart; every other section, row, field and comment as given. None when every residue
    number is an integer: the topology is read as it is."""
    lines = text.split("\n")
    changed = False
    for rows in _atom_rows(lines):
        labels = [tuple(lines[i].split(";", 1)[0].split()[2:4]) for i in rows]
        if all(_is_integer(resnr) for resnr, _ in labels):
            continue
        changed = True
        number, last = 0, None
        for i, label in zip(rows, labels, strict=True):
            if label != last:
                number, last = number + 1, label
            lines[i] = _renumbered(lines[i], number)
    return "\n".join(lines) if changed else None


def changed_beyond_residues(source: str, derived: str) -> list[int]:
    """The 1-based lines at which ``derived`` differs from ``source`` in anything but an
    ``[ atoms ]`` row's residue number: atom count and order, names, types, charges, masses,
    comments and every other line are the copy's to keep. Empty when it kept them."""
    a, b = source.split("\n"), derived.split("\n")
    if len(a) != len(b) or _atom_rows(a) != _atom_rows(b):
        return [min(len(a), len(b)) + 1]
    rows = {i for section in _atom_rows(a) for i in section}
    out = []
    for i, (was, now) in enumerate(zip(a, b, strict=True)):
        if was == now:
            continue
        was_body, _, was_note = was.partition(";")
        now_body, _, now_note = now.partition(";")
        kept = was_body.split(), now_body.split()
        if i not in rows or was_note != now_note or kept[0][:2] + kept[0][3:] != (
                kept[1][:2] + kept[1][3:]) or not _is_integer(kept[1][2]):
            out.append(i + 1)
    return out


def needs_numbering(topology: Path, data_dir: str | None) -> bool:
    """Whether any ``[ atoms ]`` row the topology reaches through its includes (every
    branch) holds a residue number MiMiCPy cannot read as an integer."""
    from myrmidon.engines.gromacs.manifest import Closure

    closure = Closure(topology, [Path(data_dir)] if data_dir else [], [])
    return residue_numbered("\n".join(closure.raw)) is not None


def prepqm_topology(ctx, topology: Path, structure: Path, data_dir: str | None,
                    into: Path) -> Path:
    """The topology prepqm reads for the system ``topology`` holds: the file itself when
    every residue number it reaches is an integer, else a copy written into ``into``: the
    topology as grompp preprocesses it (includes resolved under the study's recorded
    context), its residue column numbered by :func:`residue_numbered`, and checked by
    :func:`changed_beyond_residues`. The system's own files are never written. Raises
    ConversionFailed when grompp cannot preprocess it or the copy changes anything else."""
    if not needs_numbering(topology, data_dir):
        return topology
    from myrmidon.core.manifest import Context, manifest_location, read_manifest
    from myrmidon.engines.gromacs.manifest import _preprocess

    location = manifest_location(ctx.workspace, topology)
    held = read_manifest(location) if location.is_file() else None
    context = held.context if held is not None else Context()
    with tempfile.TemporaryDirectory(dir=into, prefix=".prepqm-") as scratch:
        text, stopped, _ = _preprocess(ctx, topology, structure, context, Path(scratch),
                                       "system")
    if text is None:
        raise ConversionFailed("grompp could not preprocess the topology prepqm reads: "
                               + "; ".join(stopped))
    derived = residue_numbered(text)
    if derived is None:  # the include walk reached a branch grompp did not take
        return topology
    differs = changed_beyond_residues(text, derived)
    if differs:
        raise ConversionFailed(f"the topology numbered for prepqm differs from the system's "
                               f"beyond the residue column at line(s) {differs[:5]}")
    path = into / DERIVED_TOPOLOGY
    path.write_text(derived)
    return path


def partition_qm(ctx: ToolContext, params) -> Observation:
    """prepqm on ``params``' selection commands, into the stage the coupled runs belong to (a
    directory of its own when the stage already holds a selection's input), and what the
    region it wrote holds."""
    precheck(ctx, _gate(params))
    stage = ctx.workspace.stage(params.stage)
    if (stage / "cpmd.inp").exists():  # a mandate may hold what an earlier selection wrote
        stage = ctx.workspace.run_dir(stage, "selection")
    gmx = ctx.engines.get("gromacs")
    data_dir = gmx.data_dir if gmx else None
    topology, coords = resolve_in_ws(ctx, params.topology), resolve_in_ws(ctx, params.coords)
    try:
        read = prepqm_topology(ctx, topology, coords, data_dir, stage)
    except ConversionFailed as exc:  # No data lost: its cause is the refusal's message
        return failed(
            HARNESS_CONVERSION_FAILED, str(exc),
            "Myrmidon could not derive the form of the system prepqm reads: this is the "
            "harness's limitation to report with its cause, not a file to repair; carry on "
            "with what does not depend on this partition, or stop this branch",
            summary="the QM region could not be partitioned: Myrmidon could not give prepqm "
            "the system's topology in the form it reads",
            selections=params.selections)
    argv = prepqm_argv(
        mimicpy_bin(ctx), read, coords, stage, params.qm_group, params.padding_nm, data_dir,
        resolve_in_ws(ctx, params.template) if params.template else None,
        resolve_in_ws(ctx, params.pp_info) if params.pp_info else None, params.atomtypes_map)
    stdin = "\n".join(params.selections) + f"\n{ctx.config.mimicpy_quit_cmd}\n"
    proc = process.run(ctx, "mimicpy", argv, stage, stdin=stdin)
    ndx, inp = stage / "index.ndx", stage / "cpmd.inp"
    refused = _refused(ctx, params, argv, proc, inp, ndx)
    if refused is not None:
        return refused
    sections = parse_cpmd(inp.read_text())
    root = ctx.workspace.root
    selection = stage / SELECTION_FILE
    selection.write_text("\n".join(params.selections) + "\n")
    declared = get_keyword(sections.get("SYSTEM", []), "CHARGE")
    declared_charge = (
        int(float(declared)) if declared and re.match(r"^-?\d+(\.0*)?$", declared) else None
    )
    rounded_from = rounded_charge(proc.stderr + proc.stdout)
    guessed = guessed_elements(proc.stderr + proc.stdout)
    chemistry, findings = region_chemistry(
        sections, None if rounded_from is not None else declared_charge,
        params.selections, guessed)
    manifest = system_manifest(ctx, {"topology": topology, "structure": coords},
                               cached_only=True)
    resolved_commands, command_findings = raw_selections(manifest, read, params.selections,
                                                         data_dir, params.atomtypes_map)
    findings.extend(command_findings)
    if guessed:
        selected = dict(ndx_groups(ndx.read_text())).get(params.qm_group)
        if selected is None:
            findings.append(Finding(id="QM_ELEMENT_GUESS_UNVERIFIED",
                                    message="The written index has no named QM group.",
                                    details={"group": params.qm_group}))
        else:
            findings.extend(element_guess_findings(manifest, selected, guessed))
    findings.extend(Finding.model_validate(f) for resolved in
                    getattr(params, "_resolved", {}).values() for f in resolved.get("findings", []))
    sidecar = inp.with_name(inp.name + ".myrmidon.json")
    # what the components named resolved to, apart from the commands the call added itself
    named = {"components": params.model_dump(mode="json")["components"],
             "resolved": getattr(params, "_resolved", {})} if params.components else {}
    sidecar.write_text(json.dumps({"written_by": PARTITION_TOOL, **chemistry, **named,
                                  "resolved_commands": resolved_commands},
                                  indent=1))
    artifacts = [ArtifactRef.from_path(inp, "cpmd_input", root=root),
                 ArtifactRef.from_path(ndx, "index", root=root),
                 ArtifactRef.from_path(selection, "qm_selection", root=root),
                 ArtifactRef.from_path(sidecar, "provenance", root=root),
                 *([ArtifactRef.from_path(read, "prepqm_topology", root=root)]
                   if read != topology else [])]
    uncovered, _ = pp_findings(sections, stage)
    geometry = qm_geometry(sections, source=ctx.workspace.relpath(inp))
    geom = geometry.value or {}
    findings.extend(geometry.findings(ctx.workspace.relpath(inp)))
    qm_atoms = geom.get("n_atoms")
    if uncovered:
        return refused(
            [*uncovered, *findings],
            summary="the QM region holds an element CPMD has no pseudopotential for here: "
            + "; ".join(w.message for w in uncovered),
            command=argv, artifacts=artifacts,
            selections=params.selections, qm_atoms=qm_atoms,
            pseudopotentials=qm_pseudopotentials(sections),
        )
    if rounded_from is not None:
        findings.append(Finding(
            id="QM_CHARGE_ROUNDED",
            message=f"the selected atoms' MM charges sum to {rounded_from:g}, which prepqm "
            f"rounded to {declared_charge}: a region that cuts a covalent bond or part of a "
            "residue's charge distribution sums to a non-integer, and its QM charge is the "
            "researcher's, not the rounding's",
            suggestion="say what the selection cuts, and put the charge to the researcher",
        ))
    multiplicity = chemistry["multiplicity"]
    return Observation(
        ok=True,
        summary=f"QM region selected: {qm_atoms if qm_atoms is not None else '?'} atoms; "
        f"declared charge {declared_charge if declared_charge is not None else 'absent'}"
        + (f" (prepqm rounded the selection's MM charges, {rounded_from:g})"
           if rounded_from is not None else "")
        + (f", multiplicity {multiplicity}" if multiplicity is not None
           else f", multiplicity open ({chemistry['spin_why']})")
        + (f"; QM cell {'x'.join(str(v) for v in geom['cell_bohr'])} bohr, "
           f"min vacuum {geom['min_vacuum_bohr']} bohr" if geom else ""),
        command=argv,
        artifacts=artifacts,
        findings=findings,
        qm_atoms=qm_atoms,
        declared_charge=declared_charge,
        rounded_from=rounded_from,
        derived_multiplicity=multiplicity,
        cut_bonds=chemistry["cut_bonds"],
        electrons=chemistry["electrons"],
        guessed_elements=guessed,
        resolved_commands=resolved_commands,
        selections=params.selections,
        qm_cell_bohr=geom.get("cell_bohr"),
        qm_extent_bohr=geom.get("extent_bohr"),
        min_vacuum_bohr=geom.get("min_vacuum_bohr"),
        pseudopotentials=qm_pseudopotentials(sections),
    )


def region_facts(cpmd_input: Path) -> Reading[dict]:
    """The facts of the quantum region a partition recorded in the sidecar beside its CPMD
    input: its cut bonds (the boundary selections it made), charge, multiplicity and
    electrons; empty where no partition record is beside it. A fact a record does not
    state is unread, never zero."""
    reading = Reading({})
    record = cpmd_input.with_name(cpmd_input.name + ".myrmidon.json")
    if not record.is_file():
        return reading
    try:
        data = json.loads(record.read_text())
        if not isinstance(data, dict):
            raise ValueError("a partition record is an object")
    except (OSError, ValueError) as exc:
        reading.skip("region record", str(record), str(exc))
        return reading
    reading.value = {k: data[k] for k in ("cut_bonds", "charge", "multiplicity", "electrons")
                     if k in data}
    if "cut_bonds" not in data:
        reading.skip("cut_bonds", str(record), "the partition record states no cut bonds")
    return reading
