"""Shared helpers for GROMACS tools."""

from __future__ import annotations

import re
from pathlib import Path

from myrmidon.core.artifacts import fresh_path
from myrmidon.core.tool import ToolContext
from myrmidon.engines import process
from myrmidon.engines.process import Completed
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure import gro
from myrmidon.errors import EngineNotFoundError
from myrmidon.text import tail  # noqa: F401  (engines import it from here)


def gmx_bin(ctx: ToolContext) -> str:
    info = ctx.engines.get("gromacs")
    if info is None or not info.available:
        hint = info.hint if info is not None else ""
        raise EngineNotFoundError("gromacs", hint)
    return info.path


def run_gmx(
    ctx: ToolContext,
    args: list[str],
    cwd: Path,
    stdin: process.Input = None,
    timeout: int = 600,
) -> Completed:
    """Run a quick, synchronous gmx subcommand (prep/analysis — never mdrun)."""
    return process.run(ctx, "gromacs", [gmx_bin(ctx), *args], cwd, stdin=stdin, timeout=timeout)


def read_gro_info(path: Path) -> tuple[int, tuple[float, float, float] | None]:
    """Atom count and the box line's first three numbers of a .gro file, as MDAnalysis
    reads it (`gro.read`); a file it cannot read raises ValueError with the reason."""
    structure = gro.read(path)
    if isinstance(structure, gro.GroUnread):
        raise ValueError(f"{structure.path}: {structure.reason}")
    box = structure.box_fields
    return structure.n_atoms, (box[0], box[1], box[2]) if len(box) >= 3 else None


def stage_topology(stage: Path, top: Path) -> Path:
    """Copy a topology and its same-directory includes into a stage, and return the copy.

    Two callers, one reason: a topology should be edited where the study can see it
    happen, not where it was planted.

    mimicpy fm writes rerun_<top>.top next to -top but generates the non-bonded .itp
    into the working directory, so unless the topology lives in the run directory the
    grompp rerun cannot resolve the include.

    gmx_solvate and gmx_genion edit the topology in place. Doing that to a planted file
    destroys the study's own starting point, and the input hash the ledger recorded no
    longer names a file that exists. Staging first leaves the planted original untouched.

    Relative includes shipped alongside the topology are staged too, or the copy's
    #include lines would not resolve from its new directory.
    """
    import shutil

    staged = stage / top.name
    if staged.resolve() != top.resolve():
        shutil.copy(top, staged)
        for line in top.read_text(errors="replace").splitlines():
            m = re.match(r'\s*#include\s+"([^"]+)"', line)
            if not m:
                continue
            inc = m.group(1)
            if "/" in inc:
                # directory-shipped force field (e.g. amber99sb-ildn.ff/forcefield.itp)
                top_dir = inc.split("/", 1)[0]
                src_dir = (top.parent / top_dir).resolve()
                if src_dir.is_dir() and not (stage / top_dir).exists():
                    shutil.copytree(src_dir, stage / top_dir)
            elif (top.parent / inc).exists():
                shutil.copy(top.parent / inc, stage / inc)
    return staged


def extract_energy_series(ctx: ToolContext, edr: Path, terms: list[str], stage: Path
                          ) -> tuple[Path, Completed]:
    """``gmx energy`` for the named terms of an energy file, into an .xvg under ``stage``
    named after the energy file and never overwritten, so a report re-reads the file the
    ledger recorded; (the .xvg, the process). The file exists only when the process
    succeeded."""
    xvg = fresh_path(stage / f"{edr.stem}_energy.xvg")
    from myrmidon.engines.gromacs.simulated import energy_series

    simulated = energy_series(edr, terms)
    if simulated is not None:  # a simulated run's: its series are in its sidecar
        xvg.write_text(simulated)
        return xvg, Completed(["energy", "-f", str(edr)], 0, "", "")
    proc = run_gmx(ctx, ["energy", "-f", str(edr), "-o", str(xvg)], cwd=stage,
                   stdin="\n".join(terms) + "\n\n")
    return xvg, proc


def energy_terms(ctx: ToolContext, edr: Path) -> Reading[list[str]]:
    """The labels of the terms an energy file holds, as ``gmx energy`` lists them when asked
    for none (its menu); a simulated run's from its sidecar."""
    from myrmidon.analysis.energy import energy_menu
    from myrmidon.engines.synthetic import written

    held = written(edr)
    if held is not None:
        return Reading(list(held.get("terms", {})))
    stage = ctx.workspace.stage("analysis")
    proc = run_gmx(ctx, ["energy", "-f", str(edr), "-o", str(stage / f"{edr.stem}_menu.xvg")],
                   cwd=stage, stdin="0\n")
    menu = energy_menu(proc.stderr + "\n" + proc.stdout)
    read = Reading(menu)
    if not menu:
        read.skip("energy menu", str(edr), f"gmx energy listed no term (exit {proc.returncode})")
    return read


def join_trajectories(ctx: ToolContext, paths: list[Path], out: Path, continuous: bool = False
                      ) -> Completed:
    """``gmx trjcat``: the trajectories one after another in the order given; the joined file
    exists only when the process succeeded. ``continuous``: the segments of one run, each
    re-timed to start where the one before it ended (``-settime``, ``c``), the frame they share
    at the join kept once; else every frame each holds kept with its own time (``-cat``)."""
    files = [str(p) for p in paths]
    if continuous:
        return run_gmx(ctx, ["trjcat", "-f", *files, "-settime", "-o", str(out)],
                       cwd=out.parent, stdin="0\n" + "c\n" * (len(files) - 1))
    return run_gmx(ctx, ["trjcat", "-f", *files, "-cat", "-o", str(out)], cwd=out.parent)


def bonded_structure(ctx: ToolContext, run_input: Path, structure: Path, out: Path
                     ) -> Reading[Path | None]:
    """Atoms and bonds as a PDB, with evidence when the conversion cannot be read."""
    atoms = _atoms_in(structure)
    read = Reading(None, atoms.unread)
    if atoms.value is None:
        return read
    if atoms.value > 99_999:  # PDB serials wrap and CONECT would name wrong atoms.
        read.skip("bonded_structure", str(atoms.value), "atom count exceeds PDB serial capacity")
        return read
    frame = ["-dump", "0"] if structure.suffix in (".xtc", ".trr") else []
    proc = run_gmx(ctx, ["trjconv", "-s", str(run_input), "-f", str(structure), "-o", str(out),
                         "-conect", *frame], cwd=out.parent, stdin="0\n")
    if proc.returncode == 0 and out.is_file():
        read.value = out
    else:
        read.skip("bonded_structure", tail(proc.stderr, 3),
                  f"structure conversion did not produce a file (exit {proc.returncode})")
    return read


def _atoms_in(path: Path) -> Reading[int | None]:
    """Atom count of a structure or trajectory, with unread/unsupported evidence."""
    if path.suffix.lower() in (".pdb", ".ent"):
        from myrmidon.engines.structure.prepare import atom_count

        return atom_count(path)
    read = Reading(None)
    if path.suffix not in (".gro", ".xtc", ".trr"):
        read.skip("atom_count", str(path), "unsupported atom-count format")
        return read
    try:
        if path.suffix == ".gro":
            read.value = read_gro_info(path)[0]
        else:
            import MDAnalysis as mda

            reader = {".xtc": mda.coordinates.XTC.XTCReader,
                      ".trr": mda.coordinates.TRR.TRRReader}[path.suffix]
            with reader(str(path)) as trajectory:
                read.value = trajectory.n_atoms
    except Exception as exc:  # Reader failures must reach callers as unread evidence.
        read.skip("atom_count", str(path), str(exc))
    return read
