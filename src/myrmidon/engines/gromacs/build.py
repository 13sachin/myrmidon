"""A system built in one call: a polymer's topology, its components, a box, water, ions and
an index, each step writing files of its own.

    structure ──► pdb2gmx (or the topology given, or the force field alone)
      ──► components placed ──► editconf ──► the solvation guard ──► solvate
      ──► genion (when charged or salt is asked) ──► index

A step's files are never edited by a later one: each writes its own copy of the topology,
so every file the ledger hashes is the file on disk. A failure at a step returns the files
of every step before it, so system_build continues from the last good files."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import AtomMapping, MappedAtoms
from myrmidon.core.manifest import Context, FileRead, Manifest, SolventReplacement, write_atomically
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import ToolContext, precheck
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.facts import manifest_location, system_manifest
from myrmidon.engines.gromacs import system
from myrmidon.engines.gromacs.common import read_gro_info, run_gmx, stage_topology
from myrmidon.engines.gromacs.complex import Component, Refusal, assemble
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.gromacs.itp import expanded_topology, molecule_layout, parse_itp_atoms
from myrmidon.engines.gromacs.prep import (
    SOLVATED_DENSITY,
    Pdb2gmxAnswers,
    Pdb2gmxPromptError,
    genion_run_input,
    pdb2gmx_charge,
    pdb2gmx_decisions,
    water_density,
)
from myrmidon.engines.gromacs.run import first_error
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure import gro as coordinates
from myrmidon.engines.structure.prepare import SystemProfile, read_structure_atoms
from myrmidon.knowledge.chemistry import solvent_template
from myrmidon.text import tail

_IONS = re.compile(r"add\s+(\d+)\s+\S+\s+ions?\s+and\s+(\d+)\s+\S+\s+ions?")
_SOLVENT = re.compile(r"Number of solvent molecules:\s*(\d+)")

_FAILURE_HINTS = {
    "GMX_PDB2GMX_FAILED": "Check the named residue against forcefield; if the error names "
    "only input hydrogens, system_build accepts ignore_hydrogens=true to regenerate them.",
    "GMX_EDITCONF_FAILED": "Check the coordinates and the requested box_type and distance_nm "
    "before retrying system_build.",
    "GMX_SOLVATE_FAILED": "Check water and the box coordinates; an already solvated system "
    "can be given to system_build with solvate=false.",
    "GROMPP_FAILED": "Correct the topology include or coordinate mismatch named by grompp "
    "before retrying system_build with the completed structure and topology.",
    "GMX_GENION_FAILED": "Check positive_ion and negative_ion against the force field's "
    "ions.itp, and concentration_mol_l against the available solvent before retrying system_build.",
    "GMX_MAKE_NDX_FAILED": "Check that the completed structure is readable; retry system_build "
    "with that structure and topology, leaving completed box, solvent and ion steps disabled.",
}


def ion_charges(itp: Path) -> Reading[dict[str, int]]:
    """Complete ion charges, with unread atoms preventing partial charge totals."""
    read = parse_itp_atoms(itp.read_text(errors="replace"))
    return Reading({mol: round(sum(a["charge"] for a in atoms))
                    for mol, atoms in read.value.items()} if not read.unread else {}, read.unread)


def salt_of(ions: dict[str, int]) -> tuple[str | None, str | None]:
    """The cation and anion of the salt a build adds when none is named, under the names
    this force field's ions.itp gives them."""
    from myrmidon.knowledge.chemistry import salt_names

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
    molecules = system.molecule_kinds(expanded_topology(top, list(search))[0])
    kinds = [{mol for mol, found in molecules.items() if found == kind}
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


def gmx_error(proc) -> str:
    """What a GROMACS program that stopped names as the cause: its first error in its own
    words, else its exit status."""
    return first_error(proc.stdout + "\n" + proc.stderr, f"exit {proc.returncode}")


def rebox_solute(structure: Path, topology: Path, manifest: Manifest, target: Path
                 ) -> tuple[Path, Path, dict[str, tuple[int, int]]]:
    """Extract the manifest's solute without moving atoms and retain every ion population."""
    source = coordinates.read(structure)
    if isinstance(source, coordinates.GroUnread):
        raise ValueError(f"{source.path}: {source.reason}")
    if manifest.status != "resolved" or manifest.n_atoms != source.n_atoms:
        raise ValueError("reboxing needs a resolved manifest matching the source structure")
    kept = [c for c in manifest.components if c.kind not in ("solvent", "ions")]
    if not kept:
        raise ValueError("the source manifest contains no solute")
    ions = {}
    for c in manifest.components:
        if c.kind == "ions":
            if c.atoms_per_copy != 1:
                raise ValueError(f"genion cannot restore polyatomic ion {c.molecule}")
            if c.charge is None or not c.charge or abs(c.charge - round(c.charge)) > 1e-3:
                raise ValueError(f"the charge of ion {c.molecule} is unresolved")
            ions[c.molecule] = (ions.get(c.molecule, (0, 0))[0] + c.copies, round(c.charge))
    gro = target / "solute.gro"
    coordinates.subset(structure, [(c.start, c.end) for c in kept], gro)
    remove = {c.molecule for c in manifest.components if c.kind in ("solvent", "ions")}
    lines, section = [], ""
    for line in topology.read_text().splitlines():
        fields = line.split(";")[0].split()
        match = re.match(r"\s*\[\s*(\w+)\s*\]", line)
        if match:
            section = match[1].lower()
        if section == "molecules" and fields and fields[0] in remove:
            continue
        lines.append(line)
    top = target / "solute.top"
    top.write_text("\n".join(lines) + "\n")
    return gro, top, ions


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

    def stop(step: str, why: str, proc=None, found=(), code: str = "") -> Observation:
        """``step`` stopped: refused on its findings, else failed under ``code`` with
        ``why`` in the engine's own words."""
        retry = None
        if done:
            params = p.model_dump(mode="json")
            # Reboxing carries original-ion populations and atom descent from its source.
            # A partial rebox cannot be resumed as an ordinary build without losing them.
            if not p.rebox_from:
                params.update(structure=ws.relpath(gro), topology=ws.relpath(top), forcefield=None)
                params.update(termini={}, disulfides="as_found", merge_chains="no")
                if "components" in done:
                    params["ligands"] = []
                if "editconf" in done:
                    params.update(box_type=None, distance_nm=None)
                if "solvate" in done:
                    params["solvate"] = False
                if "genion" in done:
                    params.update(neutralize=False, concentration_mol_l=None)
            retry = {"tool": "system_build", "parameters": params}
        data = dict(
            summary=f"{step} failed: {why}" + (
                f"; completed {', '.join(done)}; call system_build with "
                + json.dumps(retry['parameters']) if retry else ""),
            failed_step=step, completed_steps=list(done), artifacts=refs(written),
            retry=retry,
            command=list(proc.args) if proc is not None else None,
            # GROMACS writes its progress on stdout and its fatal error on stderr: the error last
            log_tail=tail(proc.stdout + "\n" + proc.stderr, 30) if proc is not None else None,
            **facts)
        if found:
            return refused([*found, *findings], **data)
        return failed(code, why, hint=_FAILURE_HINTS.get(code, ""), findings=findings, **data)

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
        if p.ignore_hydrogens:
            args.append("-ignh")
        answers = None
        try:
            if p.termini or p.disulfides != "as_found" or p.merge_chains != "no":
                read = read_structure_atoms(structure)
                atoms, _ = read.value
                if read.unread or not atoms:
                    raise Pdb2gmxPromptError("interactive preparation choices require a readable "
                                           "PDB or mmCIF with deposited chain and atom identities")
                answers = Pdb2gmxAnswers(atoms, termini=p.termini, disulfides=p.disulfides,
                                        merge_chains=p.merge_chains,
                                        ignore_hydrogens=p.ignore_hydrogens)
                if p.termini:
                    args.append("-ter")
                if p.disulfides != "as_found":
                    args.append("-ss")
                if p.merge_chains != "no":
                    args += ["-merge", "interactive"]
            proc = run_gmx(ctx, args, cwd=run, stdin=answers)
        except Pdb2gmxPromptError as exc:
            # No data lost: the unanswered prompt and its requested choice become the refusal.
            return stop("pdb2gmx", str(exc), found=[Precondition(
                id="BUILD_CHOICE_UNANSWERED", message=str(exc),
                suggestion="supply the named choice using the engine's listed options",
                needs=["termini", "disulfides", "merge_chains"])])
        if proc.returncode != 0 or not gro.exists():
            return stop("pdb2gmx", gmx_error(proc), proc, code="GMX_PDB2GMX_FAILED")
        if answers is not None:
            answers.verify(gro, top, search)
            findings += answers.unapplied()
        out = proc.stdout + proc.stderr
        if answers is not None:
            decision_read = answers.decisions(out)
            decisions = decision_read.value
            findings += decision_read.findings("pdb2gmx output")
        else:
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
    replacement = None
    original_ions = {}
    if p.rebox_from:
        source = system_manifest(ctx, {"structure": structure, "topology": top})
        if source is None:
            return stop("rebox", "no source manifest", code="REBOX_SOURCE_UNRESOLVED")
        try:
            gro, top, original_ions = rebox_solute(structure, top, source, run)
        except coordinates.GroNotWritten as exc:  # No data lost: the writer's code and reason
            return stop("rebox", str(exc), code=exc.code)
        except ValueError as exc:
            # No data lost: Coded refusal includes the extraction exception.
            return stop("rebox", str(exc), code="REBOX_SOURCE_UNRESOLVED")
        replacement = AtomMapping(
            source=ArtifactRef.from_path(structure, "structure", root=ws.root),
            source_atoms=source.n_atoms)
        retained = [i for c in source.components if c.kind not in ("solvent", "ions")
                    for i in range(c.start, c.end + 1)]
        charge_read = _net_charge(top, search)
        charge = charge_read.value
        findings += charge_read.findings(str(top))
        written += [(gro, "structure"), (top, "topology")]
        done.append("rebox")
        facts["restored_ions"] = original_ions
        said.append("solute retained; solvent replaced and not equilibrated")
    facts["forcefield"] = forcefield

    # (b) the components, each with its atom types, restraints and one [ molecules ] row
    if p.ligands:
        components = [Component(
            structure=resolve_in_ws(ctx, c.structure), itp=resolve_in_ws(ctx, c.itp),
            restraints=resolve_in_ws(ctx, c.restraints) if c.restraints else None,
            define=c.restraints_define, label=f"ligands[{i}]") for i, c in enumerate(p.ligands)]
        made = assemble(gro, top, components, run, "complex", search)
        if isinstance(made, Refusal):
            return stop("components", made.summary, found=made.findings)
        gro, top = made.gro, made.top
        if made.net_charge is not None:
            charge = made.net_charge
        elif charge is not None:  # the polymer's charge from pdb2gmx, the components' added
            placed_read = parse_itp_atoms(expanded_topology(top, search)[0])
            findings += placed_read.findings(str(top))
            placed = placed_read.value
            charge = None if placed_read.unread else charge + sum(
                sum(a["charge"] for a in placed.get(c.molecule, [])) for c in made.placed)
        written += [(gro, "structure"), (top, "topology"),
                    *((path, "itp") for path in made.includes)]
        done.append("components")
        facts["components"] = [vars(c) for c in made.placed]
        facts["convention_unchecked"] = [c.molecule for c in made.placed
                                         if not c.convention_checked]
        said.append("components " + ", ".join(
            f"{c.molecule} ({c.atoms} atoms" + (f", restrained under -D{c.define}"
                                                if c.define else "") + ")"
            for c in made.placed))
    elif charge is None:
        charge_read = _net_charge(top, search)
        charge = charge_read.value
        findings += charge_read.findings(str(top))

    # (c) the box, then whether it already holds the solvent
    if p.box_type is not None:
        boxed = run / "boxed.gro"
        proc = run_gmx(ctx, ["editconf", "-f", str(gro), "-o", str(boxed), "-c",
                             "-d", str(p.distance_nm), "-bt", p.box_type], cwd=run)
        if proc.returncode != 0 or not boxed.exists():
            return stop("editconf", gmx_error(proc), proc, code="GMX_EDITCONF_FAILED")
        if replacement is not None:
            try:
                coordinates.with_box(gro, boxed, boxed)
            except coordinates.GroNotWritten as exc:  # No data lost: the reason stops the build
                return stop("editconf", str(exc), code=exc.code)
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
        density_reading = water_density(gro)
        count, name, density = density_reading.value
        findings += density_reading.findings(str(gro))
        if density is not None and density > SOLVATED_DENSITY:
            return stop("solvate", f"the box already holds {count} {name}", found=[Precondition(
                id="SOLVATE_ALREADY_SOLVATED",
                message=f"{ws.relpath(gro)} holds {count} {name} molecules, {density:.1f} per "
                "nm³ of its box: it is solvated, and a second solvation wraps a shell around it",
                suggestion="build it with solvate false, or from the bare solute",
                needs=["solvate"])])

        # (d) water, from the template of the water model's geometry, its molecule defined
        solvated, top_s = run / "solvated.gro", run / "solvated.top"
        shutil.copy(top, top_s)
        solvent_read = parse_itp_atoms(expanded_topology(top_s, search)[0])
        findings += solvent_read.findings(str(top_s))
        if "SOL" not in solvent_read.value and not forcefield:
            return stop("solvate", "the topology defines no water and names no force field",
                        found=[Precondition(id="SOLVATE_WATER_UNDEFINED",
                            message="The supplied topology has no SOL molecule definition or "
                                    "parent force field from which to include the water model.",
                            suggestion="For standalone components, pass their structure and itp "
                                       "in ligands with forcefield and water, leaving structure "
                                       "and topology unset; for an existing system, supply its "
                                       "complete topology including the water model.",
                            needs=["topology", "ligands", "forcefield", "water"])])
        if "SOL" not in solvent_read.value and forcefield:
            top_s.write_text(with_water_model(top_s.read_text(), forcefield, p.water))
        proc = run_gmx(ctx, ["solvate", "-cp", str(gro), "-cs", solvent_template(p.water),
                             "-o", str(solvated), "-p", str(top_s)], cwd=run)
        if proc.returncode != 0 or not solvated.exists():
            return stop("solvate", gmx_error(proc), proc, code="GMX_SOLVATE_FAILED")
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
    density_reading = water_density(gro)
    density = density_reading.value[2]
    findings += density_reading.findings(str(gro))
    wet = p.solvate or (density is not None and density > SOLVATED_DENSITY)
    ion_passes = list(original_ions.items()) if replacement is not None else [(None, None)]
    for ion_name, population in ion_passes:
        if not wet or (replacement is None and not (
                (p.neutralize and charged) or p.concentration_mol_l)):
            continue
        ions_itp = next((d / f"{forcefield}.ff" / "ions.itp" for d in (run, *search)
                         if forcefield and (d / f"{forcefield}.ff" / "ions.itp").is_file()), None)
        ions_read = ion_charges(ions_itp) if ions_itp is not None else Reading({})
        findings += ions_read.findings(str(ions_itp))
        salt = salt_of(ions_read.value)
        pos, neg = p.positive_ion or salt[0], p.negative_ion or salt[1]
        if population:
            count, valence = population
            pos, neg = ion_name, ion_name
        if pos is None or neg is None:
            return stop("genion", "no ion names", found=[Precondition(
                id="BUILD_IONS_UNRESOLVED",
                message="no ions are named, and "
                + (f"{forcefield}.ff/ions.itp" if forcefield else "no force field")
                + " names no sodium and chloride molecules here",
                suggestion="name positive_ion and negative_ion as the force field's ions.itp "
                "names its molecules", needs=["positive_ion", "negative_ion"])])
        facts.update(positive_ion=pos, negative_ion=neg, ions_from=", ".join(dict.fromkeys(
            "given" if given else f"{forcefield}.ff/ions.itp"
            for given in (p.positive_ion, p.negative_ion))))
        if population:
            facts["ions_from"] = "source manifest"
        ion_run = run / f"ions_{len(done)}" if replacement is not None else run
        ion_run.mkdir(exist_ok=True)
        tpr, files, proc = genion_run_input(ctx, ion_run, gro, top)
        written += files
        if tpr is None:
            return stop("genion", f"grompp could not make genion's run input: "
                        f"{gmx_error(proc)}", proc, code="GROMPP_FAILED")
        suffix = f"ionized_{len(done)}" if replacement is not None else "ionized"
        ionized, top_i = run / f"{suffix}.gro", run / f"{suffix}.top"
        shutil.copy(top, top_i)
        # genion replaces molecules of one continuous group, named as the molecule it edits
        # in [ molecules ]: the bulk water alone, not crystal waters kept before a component
        bulk = bulk_water(top, read_gro_info(gro)[0], search)
        group = bulk[0] if bulk else "SOL"
        args = ["genion", "-s", str(tpr), "-o", str(ionized), "-p", str(top_i),
                "-pname", pos, "-nname", neg, *(["-neutral"] if p.neutralize else []),
                *(["-conc", str(p.concentration_mol_l)] if p.concentration_mol_l else [])]
        if population:
            count, valence = population
            args = ["genion", "-s", str(tpr), "-o", str(ionized), "-p", str(top_i),
                    "-pname" if valence > 0 else "-nname", ion_name,
                    "-pq" if valence > 0 else "-nq", str(valence),
                    "-np" if valence > 0 else "-nn", str(count)]
        if bulk is not None:
            index_with(run / "genion.ndx", [bulk], keep=False)
            args += ["-n", str(run / "genion.ndx")]
        proc = run_gmx(ctx, args, cwd=run, stdin=f"{group}\n")
        if proc.returncode != 0 or not ionized.exists():
            return stop("genion", gmx_error(proc), proc, code="GMX_GENION_FAILED")
        m = _IONS.search(proc.stdout + proc.stderr)
        n_pos, n_neg = (int(m.group(1)), int(m.group(2))) if m else (None, None)
        facts.update(n_ions_positive=n_pos, n_ions_negative=n_neg)
        gro, top = ionized, top_i
        written += [(gro, "structure"), (top, "topology")]
        done.append("genion")
        said.append(f"+{n_pos} {pos} / -{n_neg} {neg} ({facts['ions_from']})")
        if charge is not None and population:
            charge = round(charge + population[0] * population[1], 4)
        elif charge is not None and n_pos is not None:
            charge = round(charge + n_pos - n_neg, 4)
    if not wet and charged and p.neutralize:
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
        return stop("index", gmx_error(proc), proc, code="GMX_MAKE_NDX_FAILED")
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
    net_read = _net_charge(final_top, search)
    net = net_read.value
    findings += net_read.findings(str(final_top))
    net = net if net is not None else charge
    final = [(final_gro, "structure"), (final_top, "topology"), (ndx, "index")]
    manifest = system_manifest(ctx, {"topology": final_top, "structure": final_gro,
                                     "index": ndx}, Context())
    apart = [f for f in (manifest.findings if manifest is not None else [])
             if isinstance(f, Finding) and f.severity == "block"]
    if apart:
        return stop("manifest", apart[0].message, found=apart)
    mapping_input = []
    if replacement is not None:
        for path, role in [*final, *written]:
            if role == "structure":
                count = read_gro_info(path)[0]
                if count < len(retained):
                    return stop("rebox", "a build output lost solute atoms",
                                code="REBOX_SOLUTE_LOST")
                replacement.targets.append(MappedAtoms(
                    target=ArtifactRef.from_path(path, role, root=ws.root),
                    source_ordinals=[*retained, *([None] * (count - len(retained)))]))
        mapping_path = run / "atom_mapping.json"
        mapping_path.write_text(replacement.model_dump_json(indent=1))
        mapping = ArtifactRef.from_path(mapping_path, "atom_mapping", root=ws.root)
        replacement = AtomMapping.read(mapping_path, mapping.sha256)
        if manifest is not None:
            manifest.solvent_replacement = SolventReplacement(mapping=FileRead(
                role="atom_mapping", path=mapping.path, sha256=mapping.sha256))
            manifest = manifest.sealed()
            write_atomically(manifest_location(ws, final_top), manifest)
        mapping_input = [mapping]
        written.append((mapping_path, "atom_mapping"))
    box_read = system.box_geometry(final_gro)
    findings += box_read.findings(str(final_gro))
    return Observation(
        ok=True,
        summary=f"Built {ws.relpath(final_gro)}: " + "; ".join(said)
        + f"; {n_atoms} atoms, net charge " + (f"{net:g}" if net is not None else "not read"),
        artifacts=refs([*final, *written]), inputs=mapping_input,
        findings=findings,
        structure=ws.relpath(final_gro), topology=ws.relpath(final_top),
        index=ws.relpath(ndx), completed_steps=done, n_atoms=n_atoms,
        net_charge=net,
        manifest=manifest.view() if manifest is not None else None,
        system_profile=profile.model_dump(exclude_defaults=True),
        **{**facts, "box_nm": box, "box": box_read.value.model_dump()})


def _net_charge(top: Path, search: tuple[Path, ...]) -> Reading[float | None]:
    """The complete system charge, or unknown with the rows that could not be read."""
    text, missing = expanded_topology(top, search)
    read = parse_itp_atoms(text)
    charges = {m: sum(a["charge"] for a in atoms) for m, atoms in read.value.items()}
    layout = molecule_layout(text)
    # Explicit charges for every molecule do not depend on force-field parameters.
    if any(m not in charges for m, _, _ in layout):
        for name in missing:
            read.skip("include", name, "topology include not found")
    value = None
    if not read.unread and layout and all(m in charges for m, _, _ in layout):
        value = round(sum(n * charges[m] for m, n, _ in layout), 4) + 0.0
    return Reading(value, read.unread)
