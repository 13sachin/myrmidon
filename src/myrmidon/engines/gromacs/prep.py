"""What system preparation reads back: the solvent a structure holds and how densely, what
pdb2gmx decided without being asked, the run input genion reads, and an output as an
artifact of the study."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.tool import ToolContext
from myrmidon.engines.reading import Reading


def artifact(ctx: ToolContext, path: Path, role: str) -> ArtifactRef:
    return ArtifactRef.from_path(path, role, root=ctx.workspace.root)


#: residue names that mean "this is already solvent". GROMACS' own water models plus the
#: two spellings the PDB uses.
SOLVENT_RESIDUES = frozenset({"SOL", "WAT", "HOH", "TIP3", "TIP3P", "SPC", "SPCE", "T3P"})

#: water molecules per nm³ above which a box is solvated: bulk water holds about 33, and a
#: handful of crystal waters kept in a fresh box well under 1
SOLVATED_DENSITY = 5.0


def count_solvent_residues(structure: Path) -> tuple[int, str]:
    """(how many solvent molecules the coordinate file already holds, their name).

    Read off the .gro's residue column — the same place GROMACS reads it.
    """
    seen: set[str] = set()
    name = ""
    for line in structure.read_text(errors="replace").splitlines()[2:]:
        if len(line) < 10:
            continue
        residue = line[5:10].strip().upper()
        if residue in SOLVENT_RESIDUES:
            name = residue
            seen.add(line[:10])
    return len(seen), name


def water_density(structure: Path) -> Reading[tuple[int, str, float | None]]:
    """Water count and density, with evidence when the box cannot be read."""
    read = Reading((0, "", None))
    try:
        count, name = count_solvent_residues(structure)
        lines = structure.read_text().splitlines()
    except OSError as exc:
        read.skip("structure", str(structure), str(exc))
        return read
    read.value = count, name, None
    row = lines[-1] if lines else ""
    try:
        box = [float(x) for x in row.split()]
        if len(box) not in (3, 9) or not all(map(math.isfinite, box)):
            raise ValueError("box requires three or nine fields")
    except ValueError:
        read.skip("box", row, "missing or invalid box vectors")
        return read
    volume = box[0] * box[1] * box[2]
    if volume <= 0:
        read.skip("box", row, "box has no positive volume")
    else:
        read.value = count, name, count / volume
    return read


_CHAIN = re.compile(r"Processing chain \d+ '(\S*)'")
_HIS = re.compile(r"Will use (\S+) for residue (\d+)")
_SS = re.compile(r"Linking (\w+)-(\d+) \S+ and (\w+)-(\d+) \S+")
_TERMINUS = re.compile(r"Identified residue (\S+) as a (starting|ending) terminus")
_CHARGE = re.compile(r"[Tt]otal charge( in system)?\s*[:=]?\s*(-?[\d.]+)")


def pdb2gmx_charge(text: str) -> float | None:
    """The net charge pdb2gmx reports: its total over the system when it prints one (a
    structure of several chains), else the one chain's."""
    found = _CHARGE.findall(text)
    if not found:
        return None
    totals = [q for in_system, q in found if in_system] or [q for _, q in found]
    return float(totals[-1])


def pdb2gmx_decisions(text: str) -> dict[str, list[str]]:
    """What pdb2gmx decided from its own heuristics, read from its output, by the chain it
    was processing: each histidine's tautomer (``"A:HIS15: HISD"``), each chain's termini
    (``"A:LYS1: start"``), each disulfide it linked (``"CYS6-CYS127"``, by residue number
    as pdb2gmx says it)."""
    out: dict[str, list[str]] = {"tautomers": [], "disulfides": [], "termini": []}
    chain = ""
    for line in text.splitlines():
        if m := _CHAIN.search(line):
            chain = f"{m.group(1)}:" if m.group(1) else ""
        elif m := _HIS.search(line):
            out["tautomers"].append(f"{chain}HIS{m.group(2)}: {m.group(1)}")
        elif m := _TERMINUS.search(line):
            out["termini"].append(
                f"{chain}{m.group(1)}: {'start' if m.group(2) == 'starting' else 'end'}")
        elif m := _SS.search(line):
            out["disulfides"].append(f"{m.group(1)}{m.group(2)}-{m.group(3)}{m.group(4)}")
    return out


def genion_run_input(ctx: ToolContext, stage: Path, coords: Path, topology: Path):
    """(the .tpr genion reads, the files written for it, grompp's finished process). Rendered
    from the gromacs.genion template, with its sidecar, and preprocessed by grompp, so that no
    caller builds the scaffold by hand; the .tpr is None when grompp failed."""
    from myrmidon.engines.gromacs.common import run_gmx
    from myrmidon.engines.gromacs.mdp import render_mdp
    from myrmidon.knowledge.stage import TemplateStore, flattened

    store = TemplateStore.default()
    template = store.get("gromacs.genion")
    forms, sources = flattened(template, store)
    # every key a plain value: genion's run input reads nothing of a stage or the system
    values = {key: form.value for key, form in forms.items() if form.value is not None}
    origin = {key: f"template:{template.ref}" for key in values}
    mdp = stage / "ions.mdp"
    mdp.write_text(render_mdp(values, origin, [
        "written by myrmidon: the run input genion reads",
        f"inputset: {template.id} v{template.version}"]))
    mdp.with_name(mdp.name + ".myrmidon.json").write_text(json.dumps({
        "inputset": template.id, "protocol_version": template.version, "renders": "mdp",
        "values": values, "origin": origin, "overrides": {}, "invariants": [],
        "sources": [x.model_dump(exclude_none=True) for x in sources],
        "written_by": "genion"}, indent=1, sort_keys=True))
    tpr = stage / "ions.tpr"
    proc = run_gmx(ctx, ["grompp", "-f", str(mdp), "-c", str(coords), "-p", str(topology),
                         "-o", str(tpr), "-po", str(stage / "ions_mdout.mdp")], cwd=stage)
    ok = proc.returncode == 0 and tpr.exists()
    return (tpr if ok else None), [(mdp, "mdp"), *([(tpr, "tpr")] if ok else [])], proc
