"""A system built in one call: a polymer's topology, its components, a box, water, ions and
an index, each step writing files of its own.

    structure ──► pdb2gmx (or the topology given, or the force field alone)
      ──► components placed ──► editconf ──► the solvation guard ──► solvate
      ──► genion (when charged or salt is asked) ──► index

A step's files are never edited by a later one: each writes its own copy of the topology,
so every file the ledger hashes is the file on disk. A failure at a step returns the files
of every step before it, so the step's own tool continues from the last good file."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, sha256_cached
from myrmidon.core.manifest import Context
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, precheck
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.facts import system_manifest
from myrmidon.engines.gromacs import system
from myrmidon.engines.gromacs.common import read_gro_info, run_gmx, stage_topology
from myrmidon.engines.gromacs.complex import Component, Refusal, assemble
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.gromacs.itp import expanded_topology, molecule_layout, parse_itp_atoms
from myrmidon.engines.gromacs.prep import (
    SOLVATED_DENSITY,
    genion_run_input,
    pdb2gmx_charge,
    pdb2gmx_decisions,
    water_density,
)
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.structure import SystemProfile
from myrmidon.knowledge.residues import solvent_template
from myrmidon.text import tail

_IONS = re.compile(r"add\s+(\d+)\s+\S+\s+ions?\s+and\s+(\d+)\s+\S+\s+ions?")
_SOLVENT = re.compile(r"Number of solvent molecules:\s*(\d+)")


def ion_charges(itp: Path) -> dict[str, int]:
    """molecule -> its net charge, rounded, for each molecule of a force field's ions.itp."""
    return {mol: round(sum(a["charge"] for a in atoms))
            for mol, atoms in parse_itp_atoms(itp.read_text(errors="replace")).items()}


def salt_of(ions: dict[str, int]) -> tuple[str | None, str | None]:
    """The cation and anion of the salt a build adds when none is named, under the names
    this force field's ions.itp gives them."""
    from myrmidon.knowledge.residues import salt_names

    positive, negative = salt_names()
    return (next((n for n in positive if ions.get(n) == 1), None),
            next((n for n in negative if ions.get(n) == -1), None))


def laid_out(top: Path, n_atoms: int, search: tuple[Path, ...]
             ) -> list[tuple[str, int, int, int]] | None:
    """(molecule, copies, atoms per copy, its first atom) for every [ molecules ] row, as
    the topology lays the structure's ``n_atoms`` out; None when the layout cannot be
    followed. A molecule whose definition is not read is sized from the atom count when it
    is the only one, in one copy."""
    layout = molecule_layout(expanded_topology(top, search)[0])
    unknown = [i for i, (_, _, size) in enumerate(layout) if size is None]
    known = sum(n * size for _, n, size in layout if size is not None)
    if len(unknown) > 1 or (unknown and layout[unknown[0]][1] != 1):
        return None
    out, start = [], 1
    for mol, n, size in layout:
        size = size if size is not None else n_atoms - known
        if size <= 0:
            return None
        out.append((mol, n, size, start))
        start += n * size
    return out if start - 1 == n_atoms else None


def _solvent_molecules(top: Path, search: tuple[Path, ...]) -> tuple[set[str], set[str]]:
    """(the water molecules, the ions) of a topology, as its subsystems read them."""
    parts = system.subsystems_of(top, list(search))
    kinds = [{m for part in parts.values() if part["kind"] == kind for m in part["molecules"]}
             for kind in ("solvent", "ions")]
    return kinds[0], kinds[1]


def layout_groups(top: Path, n_atoms: int, search: tuple[Path, ...]
                  ) -> tuple[list[int], list[int]] | None:
    """(the solute's atoms, the water's and ions') as the topology lays the structure out;
    None when the layout cannot be followed."""
    rows = laid_out(top, n_atoms, search)
    if rows is None:
        return None
    water, ions = _solvent_molecules(top, search)
    solute, solvent = [], []
    for mol, n, size, start in rows:
        (solvent if mol in water | ions else solute).extend(range(start, start + n * size))
    return solute, solvent


def bulk_water(top: Path, n_atoms: int, search: tuple[Path, ...]
               ) -> tuple[str, list[int]] | None:
    """(the molecule, the atoms) of the system's last water row: the bulk solvent genion
    replaces, apart from crystal waters kept before a component; None when the layout
    cannot be followed or holds no water."""
    rows = laid_out(top, n_atoms, search)
    water, _ = _solvent_molecules(top, search)
    last = next((r for r in reversed(rows or []) if r[0] in water), None)
    if last is None:
        return None
    mol, n, size, start = last
    return mol, list(range(start, start + n * size))


def with_water_model(text: str, forcefield: str, water: str) -> str:
    """A topology that defines no water, with the force field's model of ``water`` included
    before its ``[ system ]``, where grompp reads molecule definitions."""
    m = re.search(r"^\s*\[\s*system\s*\]", text, re.MULTILINE | re.IGNORECASE)
    at = m.start() if m else len(text)
    return text[:at] + f'; Include water topology\n#include "{forcefield}.ff/{water}.itp"\n\n' \
        + text[at:]


def index_with(ndx: Path, groups: list[tuple[str, list[int]]], keep: bool = True) -> None:
    """The index file with ``groups`` in place of any of the same name, appended to the
    groups it holds (``keep``) or alone."""
    names = {name.lower() for name, _ in groups}
    kept = [g for g in ndx_groups(ndx.read_text()) if g[0].lower() not in names] if keep \
        else []
    out = []
    for name, atoms in [*kept, *groups]:
        out.append(f"[ {name} ]")
        out += [" ".join(f"{a:4d}" for a in atoms[i:i + 15]) for i in range(0, len(atoms), 15)]
    ndx.write_text("\n".join(out) + "\n")


def recorded_restraints(ws, itp: Path) -> Path | None:
    """The position restraints the latest call that wrote a molecule's bytes wrote beside
    them (a parametrisation's), found in the ledger by the molecule's path or hash; None when
    no recorded call wrote both."""
    sha, rel = sha256_cached(itp), ws.relpath(itp)
    for ev in reversed(list(ws.ledger.events())):
        if ev.kind != "call" or not ev.ok:
            continue
        if not any(o.sha256 == sha or o.path == rel for o in ev.outputs):
            continue
        posre = next((o for o in ev.outputs if o.role == "position_restraints"), None)
        if posre is not None and (path := ws.root / posre.path).is_file():
            return path
    return None


def structure_findings(p) -> list[Precondition]:
    """A parametrised system's structure that GROMACS cannot read beside its topology: its
    coordinates are read as a .gro, in the topology's atom order."""
    if p.topology is None or p.structure is None or p.structure.endswith(".gro"):
        return []
    return [Precondition(
        id="BUILD_STRUCTURE_NOT_GRO",
        message=f"{p.structure} is given with the topology {p.topology}, and a parametrised "
        "system's coordinates are read as a .gro in the topology's atom order",
        suggestion="give the system's .gro, or leave topology null to parametrise the "
        "structure", needs=["structure", "topology"])]


def build_system(ctx: ToolContext, p) -> Observation:
    precheck(ctx, structure_findings(p))
    ws = ctx.workspace
    run = ws.run_dir(ws.stage("prep"), p.output_prefix)
    gmx = ctx.engines.get("gromacs")
    search = (Path(gmx.data_dir),) if gmx is not None and gmx.data_dir else ()
    done: list[str] = []
    written: list[tuple[Path, str]] = []
    said: list[str] = []
    facts: dict = {}
    findings: list[Finding] = []

    def refs(files) -> list[ArtifactRef]:
        return [ArtifactRef.from_path(path, role, root=ws.root) for path, role in files]

    def failed(step: str, why: str, proc=None, found=()) -> Observation:
        return Observation(
            ok=False, summary=f"{step} failed: {why}" + (
                f"; completed {', '.join(done)}: continue from their files with the step's "
                "own tool" if done else ""),
            failed_step=step, completed_steps=list(done), artifacts=refs(written),
            command=list(proc.args) if proc is not None else None,
            # GROMACS writes its progress on stdout and its fatal error on stderr: the error last
            log_tail=tail(proc.stdout + "\n" + proc.stderr, 30) if proc is not None else None,
            findings=[*findings, *found], **facts)

    # (a) the topology: pdb2gmx on the structure, the one given, or the force field's alone
    structure = resolve_in_ws(ctx, p.structure) if p.structure else None
    charge: float | None = None
    decisions: dict[str, list[str]] = {}
    if p.topology is not None:
        top = stage_topology(run, resolve_in_ws(ctx, p.topology))
        gro = structure
        forcefield = (fact.value if (fact := system.forcefield(top)) else None)
    elif structure is not None:
        gro, top = run / "processed.gro", run / "processed.top"
        args = ["pdb2gmx", "-f", str(structure), "-o", str(gro), "-p", str(top),
                "-i", str(run / "posre.itp"), "-ff", p.forcefield, "-water", p.water or "none"]
        proc = run_gmx(ctx, [*args, *(["-ignh"] if p.ignore_hydrogens else [])], cwd=run)
        if proc.returncode != 0 or not gro.exists():
            return failed("pdb2gmx", f"exit {proc.returncode}", proc)
        out = proc.stdout + proc.stderr
        decisions = pdb2gmx_decisions(out)
        charge = pdb2gmx_charge(out)
        forcefield = p.forcefield
        written += [(gro, "structure"), (top, "topology")]
        done.append("pdb2gmx")
        said.append(f"pdb2gmx {p.forcefield}/{p.water or 'no water'}: "
                    f"{read_gro_info(gro)[0]} atoms, "
                    f"charge {charge if charge is not None else 'not reported'}"
                    + "".join(f"; {', '.join(v)}" for v in decisions.values() if v))
    else:
        forcefield = p.forcefield
        top, gro = run / "forcefield.top", None
        includes = ["forcefield.itp", *([f"{p.water}.itp"] if p.water else []), "ions.itp"]
        top.write_text("".join(f'#include "{forcefield}.ff/{inc}"\n\n' for inc in includes)
                       + f"[ system ]\n{p.output_prefix}\n\n[ molecules ]\n")
    facts["forcefield"] = forcefield

    # (b) the components, each with its atom types, restraints and one [ molecules ] row
    if p.ligands:
        components = []
        for i, c in enumerate(p.ligands):
            itp = resolve_in_ws(ctx, c.itp)
            components.append(Component(
                structure=resolve_in_ws(ctx, c.structure), itp=itp,
                restraints=(resolve_in_ws(ctx, c.restraints) if c.restraints
                            else recorded_restraints(ws, itp)),
                define=c.restraints_define, label=f"ligands[{i}]"))
        made = assemble(gro, top, components, run, "complex", search)
        if isinstance(made, Refusal):
            return failed("components", made.summary, found=made.findings)
        gro, top = made.gro, made.top
        if made.net_charge is not None:
            charge = made.net_charge
        elif charge is not None:  # the polymer's charge from pdb2gmx, the components' added
            placed = parse_itp_atoms(expanded_topology(top, search)[0])
            charge += sum(sum(a["charge"] for a in placed.get(c.molecule, []))
                          for c in made.placed)
        written += [(gro, "structure"), (top, "topology")]
        done.append("components")
        facts["components"] = [vars(c) for c in made.placed]
        facts["convention_unchecked"] = [c.molecule for c in made.placed
                                         if not c.convention_checked]
        said.append("components " + ", ".join(
            f"{c.molecule} ({c.atoms} atoms" + (f", restrained under -D{c.define}"
                                                if c.define else "") + ")"
            for c in made.placed))
    elif charge is None:
        charge = _net_charge(top, search)

    # (c) the box, then whether it already holds the solvent
    if p.box_type is not None:
        boxed = run / "boxed.gro"
        proc = run_gmx(ctx, ["editconf", "-f", str(gro), "-o", str(boxed), "-c",
                             "-d", str(p.distance_nm), "-bt", p.box_type], cwd=run)
        if proc.returncode != 0 or not boxed.exists():
            return failed("editconf", f"exit {proc.returncode}", proc)
        gro = boxed
        written.append((gro, "structure"))
        done.append("editconf")
        said.append(f"{p.box_type} box, {p.distance_nm} nm clearance: {read_gro_info(gro)[1]}")
        if p.distance_nm < 1.0:
            findings.append(Finding(
                id="BOX_CLEARANCE_TIGHT",
                message=f"solute-box distance {p.distance_nm} nm < 1.0 nm: with 1.0-1.2 nm "
                "cutoffs the solute may see its periodic image"))
    facts["box_nm"] = read_gro_info(gro)[1]
    if p.solvate:
        count, name, density = water_density(gro)
        if density is not None and density > SOLVATED_DENSITY:
            return failed("solvate", f"the box already holds {count} {name}", found=[Precondition(
                id="SOLVATE_ALREADY_SOLVATED",
                message=f"{ws.relpath(gro)} holds {count} {name} molecules, {density:.1f} per "
                "nm³ of its box: it is solvated, and a second solvation wraps a shell around it",
                suggestion="build it with solvate false, or from the bare solute",
                needs=["solvate"])])

        # (d) water, from the template of the water model's geometry, its molecule defined
        solvated, top_s = run / "solvated.gro", run / "solvated.top"
        shutil.copy(top, top_s)
        if "SOL" not in parse_itp_atoms(expanded_topology(top_s, search)[0]) and forcefield:
            top_s.write_text(with_water_model(top_s.read_text(), forcefield, p.water))
        proc = run_gmx(ctx, ["solvate", "-cp", str(gro), "-cs", solvent_template(p.water),
                             "-o", str(solvated), "-p", str(top_s)], cwd=run)
        if proc.returncode != 0 or not solvated.exists():
            return failed("solvate", f"exit {proc.returncode}", proc)
        m = _SOLVENT.search(proc.stdout + proc.stderr)
        facts["n_solvent"] = int(m.group(1)) if m else None
        gro, top = solvated, top_s
        written += [(gro, "structure"), (top, "topology")]
        done.append("solvate")
        said.append(f"{facts['n_solvent']} waters from {solvent_template(p.water)}")

    # (e) ions, when the system is charged or salt is asked
    charged = charge is None or abs(charge) > 1e-3
    # water to replace: this call's, or a box brought solvated; crystal waters kept in a
    # vacuum build are solute, never counter-ions
    density = water_density(gro)[2]
    wet = p.solvate or (density is not None and density > SOLVATED_DENSITY)
    if wet and ((p.neutralize and charged) or p.concentration_mol_l):
        ions_itp = next((d / f"{forcefield}.ff" / "ions.itp" for d in (run, *search)
                         if forcefield and (d / f"{forcefield}.ff" / "ions.itp").is_file()), None)
        salt = salt_of(ion_charges(ions_itp)) if ions_itp is not None else (None, None)
        pos, neg = p.positive_ion or salt[0], p.negative_ion or salt[1]
        if pos is None or neg is None:
            return failed("genion", "no ion names", found=[Precondition(
                id="BUILD_IONS_UNRESOLVED",
                message="no ions are named, and "
                + (f"{forcefield}.ff/ions.itp" if forcefield else "no force field")
                + " names no sodium and chloride molecules here",
                suggestion="name positive_ion and negative_ion as the force field's ions.itp "
                "names its molecules", needs=["positive_ion", "negative_ion"])])
        facts.update(positive_ion=pos, negative_ion=neg, ions_from=", ".join(dict.fromkeys(
            "given" if given else f"{forcefield}.ff/ions.itp"
            for given in (p.positive_ion, p.negative_ion))))
        tpr, files, proc = genion_run_input(ctx, run, gro, top)
        written += files
        if tpr is None:
            return failed("genion", f"grompp could not make genion's run input "
                          f"(exit {proc.returncode})", proc)
        ionized, top_i = run / "ionized.gro", run / "ionized.top"
        shutil.copy(top, top_i)
        # genion replaces molecules of one continuous group, named as the molecule it edits
        # in [ molecules ]: the bulk water alone, not crystal waters kept before a component
        bulk = bulk_water(top, read_gro_info(gro)[0], search)
        group = bulk[0] if bulk else "SOL"
        args = ["genion", "-s", str(tpr), "-o", str(ionized), "-p", str(top_i),
                "-pname", pos, "-nname", neg, *(["-neutral"] if p.neutralize else []),
                *(["-conc", str(p.concentration_mol_l)] if p.concentration_mol_l else [])]
        if bulk is not None:
            index_with(run / "genion.ndx", [bulk], keep=False)
            args += ["-n", str(run / "genion.ndx")]
        proc = run_gmx(ctx, args, cwd=run, stdin=f"{group}\n")
        if proc.returncode != 0 or not ionized.exists():
            return failed("genion", f"exit {proc.returncode}", proc)
        m = _IONS.search(proc.stdout + proc.stderr)
        n_pos, n_neg = (int(m.group(1)), int(m.group(2))) if m else (None, None)
        facts.update(n_ions_positive=n_pos, n_ions_negative=n_neg)
        gro, top = ionized, top_i
        written += [(gro, "structure"), (top, "topology")]
        done.append("genion")
        said.append(f"+{n_pos} {pos} / -{n_neg} {neg} ({facts['ions_from']})")
        if charge is not None and n_pos is not None:
            charge = round(charge + n_pos - n_neg, 4)
    elif wet:
        said.append("neutral: no ions added")
    elif charged and p.neutralize:
        said.append("no water: no ions added")

    # the system's own names, then (f) its index: make_ndx's default groups, and the solute
    # and its solvent as the topology lays them out
    final_gro, final_top = run / f"{p.output_prefix}.gro", run / f"{p.output_prefix}.top"
    for made, final in ((gro, final_gro), (top, final_top)):
        if made.resolve() != final.resolve():
            shutil.copy(made, final)
    ndx = run / "index.ndx"
    proc = run_gmx(ctx, ["make_ndx", "-f", str(final_gro), "-o", str(ndx)], cwd=run, stdin="q\n")
    if proc.returncode != 0 or not ndx.exists():
        written[:0] = [(final_gro, "structure"), (final_top, "topology")]
        return failed("index", f"make_ndx exit {proc.returncode}", proc)
    n_atoms, box = read_gro_info(final_gro)
    split = layout_groups(final_top, n_atoms, search)
    if split is not None and split[1]:
        index_with(ndx, [("Solute", split[0]), ("Water_and_ions", split[1])])
    done.append("index")

    residuetypes = search[0] / "residuetypes.dat" if search else None
    defines = system.restraint_defines(final_top, list(search))
    profile = SystemProfile(
        forcefield=forcefield,
        restraint_defines=[d for d in defines.value.split() if d],
        tc_grps=system.coupling_groups(final_top, list(search), ndx, residuetypes).value,
        **decisions)
    net = _net_charge(final_top, search)
    net = net if net is not None else charge
    final = [(final_gro, "structure"), (final_top, "topology"), (ndx, "index")]
    manifest = system_manifest(ctx, {"topology": final_top, "structure": final_gro,
                                     "index": ndx}, Context())
    return Observation(
        ok=True,
        summary=f"Built {ws.relpath(final_gro)}: " + "; ".join(said)
        + f"; {n_atoms} atoms, net charge " + (f"{net:g}" if net is not None else "not read"),
        artifacts=refs([*final, *written]),
        findings=findings,
        structure=ws.relpath(final_gro), topology=ws.relpath(final_top),
        index=ws.relpath(ndx), completed_steps=done, n_atoms=n_atoms,
        net_charge=net,
        manifest=manifest.view() if manifest is not None else None,
        system_profile=profile.model_dump(exclude_defaults=True),
        **{**facts, "box_nm": box})


def _net_charge(top: Path, search: tuple[Path, ...]) -> float | None:
    """The system's net charge summed over its topology; None when a molecule is not read."""
    text, _ = expanded_topology(top, search)
    charges = {m: sum(a["charge"] for a in atoms) for m, atoms in parse_itp_atoms(text).items()}
    layout = molecule_layout(text)
    if not layout or not all(m in charges for m, _, _ in layout):
        return None
    return round(sum(n * charges[m] for m, n, _ in layout), 4) + 0.0
