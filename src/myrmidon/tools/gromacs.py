"""GROMACS's own tools: assemble a polymer with its components, prepare a system step by step
(pdb2gmx, editconf, solvate, genion), and write index groups and position restraints. The
only tool module that imports the GROMACS engine's package.

Assembling a polymer with its components: one coordinate file and one topology, each
component's atom types, molecule and restraints placed where grompp reads them
(``engines/gromacs/complex.py``), with the counts and the net charge read back.

Index groups and position restraints: gmx make_ndx and gmx genrestr.

Both read their commands from a prompt and carry on past one they cannot apply: make_ndx
prints the error and writes the index from the rest, exit 0, and a group number that
shifted under an earlier failure silently names the wrong group
(tests/fixtures/gromacs/make_ndx_missing_group.*). So the commands' output is read prompt by
prompt, and the groups are reported from the written index, never from what was asked.

genrestr numbers the restrained atoms as they are numbered in the structure it is given,
while ``[ position_restraints ]`` numbers them within their molecule. Restraining a ligand
picked out of the whole complex writes the complex's numbers into the ligand's restraints:
grompp then refuses them as out of range or, for a molecule large enough, restrains other
atoms. The topology's layout says which molecule the atoms are in and where it starts.

GROMACS system-preparation tools: pdb2gmx, editconf, solvate, genion.

Force field and water model are REQUIRED parameters — myrmidon never picks
them for you. All reported counts/charges are parsed from GROMACS output.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract, Produces, new_atoms, preserves
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import ToolContext, precheck, tool
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.gromacs.build import gmx_error, ions_added, solvent_added
from myrmidon.engines.gromacs.common import read_gro_info, run_gmx, stage_topology, tail
from myrmidon.engines.gromacs.complex import Component, Refusal, assemble
from myrmidon.engines.gromacs.index import ndx_groups, rejected_ndx_commands, resolve_repeated_names
from myrmidon.engines.gromacs.itp import expanded_topology, molecule_layout, molecule_of
from myrmidon.engines.gromacs.prep import (
    SOLVATED_DENSITY,
    artifact,
    genion_run_input,
    pdb2gmx_charge,
    pdb2gmx_decisions,
    water_density,
)
from myrmidon.engines.gromacs.system import coupling_groups, forcefield, restraint_defines
from myrmidon.engines.inputs import require_input, resolve_in_ws, stage_output
from myrmidon.engines.structure.prepare import SystemProfile
from myrmidon.tools.structure import COMPONENT_KINDS, ComponentIn


class ComplexParams(BaseModel):
    structure: str = Field(description="the polymer's coordinates (.gro), gmx_pdb2gmx's")
    topology: str = Field(description="the polymer's topology (.top), gmx_pdb2gmx's")
    ligands: list[ComponentIn] = Field(
        default_factory=list, description="the components, in order; or one through the "
        "ligand_* parameters")
    ligand_structure: str | None = Field(default=None, description="one ligand's coordinates "
                                         "(.gro), ligand_parametrize's, in the polymer's frame")
    ligand_itp: str | None = Field(default=None, description="its .itp, ligand_parametrize's")
    ligand_restraints: str | None = Field(
        default=None, description="its [ position_restraints ] (.itp), numbered within it: "
        "ligand_parametrize's position_restraints. null leaves it unrestrained")
    restraints_define: str = Field(
        default="POSRES_LIG", description="the define that switches its restraints on; the "
        "run's mdp names it in define (-DPOSRES_LIG)")
    output_prefix: str = Field(default="complex", description="bare name of the .gro/.top")

    @model_validator(mode="after")
    def _one_form(self) -> ComplexParams:
        single = self.ligand_structure is not None or self.ligand_itp is not None
        if single == bool(self.ligands) or (single and None in (self.ligand_structure,
                                                                self.ligand_itp)):
            raise ValueError("give ligands, or one ligand as ligand_structure and ligand_itp")
        return self


@tool(
    "complex_assemble",
    report_params=('structure', 'ligands', 'ligand_itp', 'ligand_restraints', 'restraints_define'),
    description="Assemble a polymer with its components from gmx_pdb2gmx's and "
                "ligand_parametrize's outputs: atom types, molecules, restraints, [ molecules ] "
                "rows, coordinates appended. Reports atom counts and the net charge read back; "
                "box, solvent and ions follow.",
    tags={"gromacs", "prep", "ligand"},
    contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                "ligands": COMPONENT_KINDS,
                                "ligand_structure": "structure", "ligand_itp": "itp",
                                "ligand_restraints": "position_restraints"},
                      produces=(Produces("structure", layout_of=new_atoms),
                                Produces("topology"), Produces("itp"))),
)
def complex_assemble(ctx: ToolContext, params: ComplexParams) -> Observation:
    protein_gro = resolve_in_ws(ctx, params.structure)
    protein_top = resolve_in_ws(ctx, params.topology)
    given = params.ligands or [ComponentIn(
        structure=params.ligand_structure, itp=params.ligand_itp,
        restraints=params.ligand_restraints, restraints_define=params.restraints_define)]
    components = [Component(
        structure=resolve_in_ws(ctx, c.structure), itp=resolve_in_ws(ctx, c.itp),
        restraints=resolve_in_ws(ctx, c.restraints) if c.restraints else None,
        define=c.restraints_define,
        label=f"ligands[{i}]" if params.ligands else "ligand_itp")
        for i, c in enumerate(given)]
    gmx_info = ctx.engines.get("gromacs")
    search = (Path(gmx_info.data_dir),) if gmx_info is not None and gmx_info.data_dir else ()
    stage = ctx.workspace.stage("complex")
    staged = stage_topology(stage, protein_top)
    prefix = stage_output(stage, f"{params.output_prefix}.top").stem
    made = assemble(protein_gro, staged, components, stage, prefix, search)
    if staged.name != f"{prefix}.top":
        staged.unlink()
    if isinstance(made, Refusal):
        return refused(made.findings, summary=made.summary)

    n_atoms, box_nm = read_gro_info(made.gro)
    charge = (f"{made.net_charge:g}" if made.net_charge is not None
              else f"not read (unresolved includes: {', '.join(made.unresolved)})")
    ff = forcefield(made.top)
    profile = SystemProfile(
        protein_atoms=made.host_atoms,
        ligand=made.placed[0].molecule if len(made.placed) == 1 else None,
        ligand_atoms=sum(c.atoms for c in made.placed),
        forcefield=ff.value if ff else None,
        restraint_defines=[d for d in restraint_defines(made.top, list(search)).value.split()
                           if d],
        tc_grps=coupling_groups(made.top, list(search)).value,
    )
    one = made.placed[0] if len(made.placed) == 1 else None
    root = ctx.workspace.root
    return Observation(
        ok=True,
        summary=f"Complex assembled: {made.host_atoms} polymer atoms + "
        + " + ".join(f"{c.atoms} {c.molecule} atoms" for c in made.placed)
        + f" = {n_atoms}; net charge {charge}"
        + "".join(f"; {c.restrained} {c.molecule} atoms restrained under -D{c.define}"
                  if c.define else f"; {c.molecule} unrestrained" for c in made.placed),
        artifacts=[ArtifactRef.from_path(made.gro, "structure", root=root),
                   ArtifactRef.from_path(made.top, "topology", root=root),
                   *(ArtifactRef.from_path(path, "itp", root=root) for path in made.includes)],
        n_atoms=n_atoms,
        box_nm=box_nm,
        net_charge=made.net_charge,
        protein_atoms=made.host_atoms,
        components=[vars(c) for c in made.placed],
        convention_unchecked=[c.molecule for c in made.placed if not c.convention_checked],
        molecule=one.molecule if one else None,
        ligand_atoms=one.atoms if one else None,
        restrained_atoms=one.restrained if one else None,
        restraints_define=one.define if one else None,
        system_profile=profile.model_dump(exclude_defaults=True),
    )


_GROUP_LINE = re.compile(r"^\s*(\d+)\s+(.+?)\s*:\s+(\d+) atoms\s*$", re.MULTILINE)


_GENRESTR_GROUP = re.compile(r"Group\s+(\d+)\s+\(\s*(.+?)\)\s+has\s+(\d+) elements")


class IndexGroup(BaseModel):
    number: int
    name: str
    atoms: int




class MakeNdxParams(BaseModel):
    structure: str = Field(description="structure the groups are built over (.gro/.pdb/.tpr)")
    commands: list[str] = Field(
        min_length=1,
        description="make_ndx commands, applied in order; the tool ends the input itself. "
        "'r LIG' (residue name), 'a CA' (atom name), groups joined by '&' or '|' — by "
        "number bare ('1 | 13') or by name in double quotes ('\"Protein\" | \"Other\"'; a "
        "bare name is a syntax error), 'r LYS & a NZ', 'name 20 Protein_LIG', 'del 20'. A new "
        "group takes the next number after the existing ones, and the default groups depend on "
        "what the system holds: read them from a first call rather than assuming them",
    )
    index: str | None = Field(default=None, description="existing .ndx to extend (-n)")
    output: str = Field(default="index.ndx", description="bare file name, written in stage")
    stage: str = Field(default="prep")

    @field_validator("commands")
    @classmethod
    def _no_quit(cls, v: list[str]) -> list[str]:
        commands = []
        for given in v:
            text = given.strip()
            # the whole command quoted as a string ('r LIG', "r LIG\nname 1 X"): the quote
            # is the writing's. make_ndx never reads ', and reads "X" as copying group X,
            # whose name is one word: a " around words with a space between is the writing's
            q = text[:1]
            if len(text) > 1 and q in "'\"" and text.endswith(q) and q not in text[1:-1] \
                    and (q == "'" or any(ch.isspace() for ch in text[1:-1])):
                text = text[1:-1]
            commands += [c.strip() for c in text.splitlines() if c.strip()]
        while commands and commands[-1] == "q":  # the end the tool writes itself
            commands.pop()
        if "q" in commands:
            raise ValueError("leave out 'q': the tool ends make_ndx's input itself, and a "
                             "'q' before the last command drops the commands after it")
        return commands


def _listed_groups(ctx: ToolContext, source: list[str], stage: Path, name: str
                   ) -> list[tuple[str, list[int]]]:
    """The groups GROMACS offers for ``source`` (``-f`` and, given, ``-n``), with their
    atoms: the index make_ndx writes when told nothing but q; none when it writes none."""
    probe = stage / f".{name}.groups.ndx"
    probe.unlink(missing_ok=True)
    listed = run_gmx(ctx, ["make_ndx", *source, "-o", str(probe)], cwd=stage, stdin="q\n")
    groups = ndx_groups(probe.read_text()) if listed.returncode == 0 and probe.exists() else []
    probe.unlink(missing_ok=True)
    return groups


@tool(
    "gmx_make_ndx",
    report_params=('structure', 'commands'),
    description="Build an index (.ndx) of atom groups with gmx make_ndx, for tc-grps, "
    "energygrps, a QM region, restraints or analysis. Reports every group with its atom "
    "count as written. A command make_ndx cannot apply is a refusal, not a smaller index "
    "(NDX_COMMAND_REJECTED).",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": ("structure", "tpr"), "index": "index"},
                      produces=(Produces("index"),)),
)
def gmx_make_ndx(ctx: ToolContext, params: MakeNdxParams) -> Observation:
    stage = ctx.workspace.stage(params.stage)
    out = stage_output(stage, params.output)
    source = ["-f", str(resolve_in_ws(ctx, params.structure))]
    if params.index:
        source += ["-n", str(resolve_in_ws(ctx, params.index))]
    args = ["make_ndx", *source, "-o", str(out)]
    commands, resolved = params.commands, []
    if any('"' in c for c in commands):  # the groups a quoted name could mean, as listed
        commands, resolved = resolve_repeated_names(
            commands, _listed_groups(ctx, source, stage, out.name))
    proc = run_gmx(ctx, args, cwd=stage, stdin="\n".join([*commands, "q"]) + "\n")
    command = list(proc.args)
    if proc.returncode != 0 or not out.exists():
        why = gmx_error(proc)
        return failed("GMX_MAKE_NDX_FAILED", why, summary=f"make_ndx failed: {why}",
                      command=command,
                      log_tail=tail(proc.stdout + "\n" + proc.stderr, 40))  # the fatal error last
    listing = proc.stdout.split("\n> ", 1)[0]
    n_before = len(_GROUP_LINE.findall(listing))
    groups = [IndexGroup(number=i, name=name, atoms=len(members))
              for i, (name, members) in enumerate(ndx_groups(out.read_text()))]
    rejected = rejected_ndx_commands(proc.stdout, params.commands)
    for cmd in params.commands:  # 'name N X' on a group that does not exist is silent
        parts = cmd.split()
        if len(parts) == 3 and parts[0] == "name" and parts[1].isdigit() and not (
                int(parts[1]) < len(groups) and groups[int(parts[1])].name == parts[2]):
            rejected.append((cmd, "no group was renamed: that group number does not exist"))
    created = groups[n_before:]
    resolution = [Finding(id="NDX_NAME_RESOLVED", message="; ".join(resolved))] if resolved else []
    if rejected:
        return refused(
            [Precondition(
                id="NDX_COMMAND_REJECTED",
                message="; ".join(f"{c!r}: {m}" for c, m in rejected),
                suggestion="the index again from the commands meant, with group numbers read "
                "from `groups` (a failed command's group still counts)",
            ), *resolution],
            summary=f"make_ndx skipped {len(rejected)} of {len(params.commands)} command(s); "
            "the index it wrote is not the one asked for",
            command=command,
            log_tail=tail(proc.stdout, 40),
            groups=groups,
            created=created,
        )
    # a rename makes no group, so it is said with what the renamed group holds
    renamed = []
    for cmd in params.commands:
        parts = cmd.split()
        if len(parts) == 3 and parts[0] == "name" and parts[1].isdigit():
            number = int(parts[1])
            if number < len(groups) and groups[number].name == parts[2]:
                renamed.append(groups[number])
    # GROMACS matches a group's name whatever its case; its default groups repeat a name for
    # one set of atoms (a residue and its molecule), which any of them means alike
    held: dict[str, set[tuple[int, ...]]] = {}
    for name, members in ndx_groups(out.read_text()):
        held.setdefault(name.lower(), set()).add(tuple(members))
    repeated = sorted({g.name for g in groups if len(held[g.name.lower()]) > 1})
    return Observation(
        ok=True,
        summary=f"index with {len(groups)} groups; made "
        + (", ".join(f"{g.number} {g.name} ({g.atoms} atoms)" for g in created) or "none")
        + ("; renamed " + ", ".join(f"{g.number} to {g.name} ({g.atoms} atoms)"
                                    for g in renamed) if renamed else ""),
        command=command,
        artifacts=[ArtifactRef.from_path(out, "index", root=ctx.workspace.root)],
        groups=groups,
        created=created,
        findings=[*([Finding(
            id="NDX_GROUP_NAME_REPEATED",
            message="groups holding different atoms are named " + ", ".join(repeated)
            + ": a run parameter naming it takes the first, whatever the others hold",
            suggestion="build the index again with one group per name")] if repeated else []),
            *resolution],
    )




class GenrestrParams(BaseModel):
    structure: str = Field(
        description="coordinates the atoms are numbered from (.gro/.pdb). For a molecule "
        "that is not the first in the system — a ligand in a complex — this is the "
        "molecule's own structure, so that its numbering starts at 1"
    )
    group: str = Field(description="group to restrain: its name or its number")
    force_constants: list[float] = Field(
        min_length=3, max_length=3,
        description="x, y, z force constants (kJ mol^-1 nm^-2); the researcher's choice. "
        "genrestr's own default is 1000 1000 1000",
    )
    topology: str = Field(
        description="the system's topology (.top): its [ molecules ] say which molecule "
        "the atoms belong to, so the numbering can be checked against it"
    )
    index: str | None = Field(default=None, description=".ndx holding the group (-n)")
    output: str = Field(default="posre_group.itp", description="bare file name")
    stage: str = Field(default="prep")


@tool(
    "gmx_genrestr",
    report_params=('structure', 'group', 'force_constants'),
    description="Write position restraints for a group with gmx genrestr. Restraints are numbered "
                "within one molecule, so a group not numbered from its molecule's first atom is "
                "refused. Reports the moleculetype the .itp must be included in.",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                "index": "index"},
                      produces=(Produces("position_restraints"),)),
)
def gmx_genrestr(ctx: ToolContext, params: GenrestrParams) -> Observation:
    stage = ctx.workspace.stage(params.stage)
    out = stage_output(stage, params.output)
    fc = [f"{v:g}" for v in params.force_constants]
    source = ["-f", str(resolve_in_ws(ctx, params.structure))]
    if params.index:
        source += ["-n", str(resolve_in_ws(ctx, params.index))]
    group, resolved = params.group, []
    if not group.strip().isdigit():  # a name GROMACS lists twice for one set of atoms
        (quoted,), resolved = resolve_repeated_names(
            [f'"{group}"'], _listed_groups(ctx, source, stage, out.name))
        group = quoted if resolved else group
    args = ["genrestr", *source[:2], "-o", str(out), "-fc", *fc, *source[2:]]
    proc = run_gmx(ctx, args, cwd=stage, stdin=group + "\n")
    command = list(proc.args)
    if proc.returncode != 0 or not out.exists():
        text = proc.stdout + "\n" + proc.stderr
        available = [IndexGroup(number=int(n), name=name, atoms=int(k))
                     for n, name, k in _GENRESTR_GROUP.findall(text)] or None
        data = dict(command=command, log_tail=tail(text, 30), available_groups=available)
        if "No such group" in text:
            return failed("GENRESTR_GROUP_NOT_FOUND", f"genrestr found no group "
                          f"{params.group!r}", "group: a name or number of available_groups, "
                          "or index: an .ndx that holds it", **data)
        why = gmx_error(proc)
        return failed("GMX_GENRESTR_FAILED", why, summary=f"genrestr failed: {why}", **data)
    atoms = [int(f[0]) for f in (ln.split() for ln in out.read_text().splitlines())
             if len(f) >= 2 and f[0].isdigit()]
    if not atoms:
        return failed("GENRESTR_NO_ATOMS", f"{params.output} restrains no atoms",
                      "group: one that holds atoms", command=command)
    top = resolve_in_ws(ctx, params.topology)
    gmx_info = ctx.engines.get("gromacs")
    search = (Path(gmx_info.data_dir),) if gmx_info is not None and gmx_info.data_dir else ()
    text, unresolved = expanded_topology(top, search)
    where = molecule_of(molecule_layout(text), atoms)
    base = dict(command=command, restrained_atoms=len(atoms), first_atom=min(atoms),
                last_atom=max(atoms), force_constants=params.force_constants)
    if where == "spans":
        return refused(
            [Precondition(
                id="GENRESTR_SPANS_MOLECULES",
                message=f"group {params.group!r} holds atoms of more than one molecule of "
                f"{params.topology}'s [ molecules ]; one [ position_restraints ] block "
                "belongs to one moleculetype",
                suggestion="restrain each molecule from a group of its own atoms",
            )],
            summary=f"atoms {min(atoms)}-{max(atoms)} lie in more than one molecule",
            **base,
        )
    if isinstance(where, tuple) and where[1] != 1:
        name, first = where
        return refused(
            [Precondition(
                id="GENRESTR_NOT_MOLECULE_NUMBERING",
                message=f"the atoms are {name}'s, whose first atom is atom {first} of "
                f"{params.structure}; inside [ moleculetype ] {name} they are numbered from "
                f"1, so these numbers are off by {first - 1}",
                suggestion=f"genrestr on {name}'s own coordinates, numbered from 1",
            )],
            summary=f"the restraints are numbered from the structure, not from {name}",
            molecule=name,
            **base,
        )
    warnings = [Finding(id="NDX_NAME_RESOLVED", message="; ".join(resolved))] if resolved else []
    if where is None:
        warnings.append(Finding(
            id="GENRESTR_LAYOUT_UNKNOWN",
            message=f"could not follow {params.topology}'s molecules as far as these atoms: "
            f"no definition read for a molecule before them (unresolved includes: "
            f"{unresolved or 'none'}); the numbering was not checked",
        ))
    molecule = where[0] if isinstance(where, tuple) else None
    return Observation(
        ok=True,
        summary=f"{len(atoms)} atoms of {params.group} restrained at {' '.join(fc)} "
        "kJ mol^-1 nm^-2"
        + (f"; include it inside [ moleculetype ] {molecule}, after its sections and "
           "before the next moleculetype, under an #ifdef the run's define names"
           if molecule else ""),
        artifacts=[ArtifactRef.from_path(out, "position_restraints", root=ctx.workspace.root)],
        findings=warnings,
        molecule=molecule,
        **base,
    )


#: GROMACS' two wordings for a structure file with no atom records
_NO_ATOMS_RE = re.compile(
    r"Read 0 atoms|Number of atoms.*\bis 0\b|deduce atomnumbers when no pdb information"
)


class Pdb2gmxParams(BaseModel):
    structure: str = Field(description="input structure (.pdb/.gro), workspace-relative")
    forcefield: str = Field(
        description="force field name, e.g. 'amber99sb-ildn' (required — never defaulted)"
    )
    water: str = Field(description="water model, e.g. 'tip3p' (required — never defaulted)")
    ignore_hydrogens: bool = Field(default=False, description="pass -ignh")
    output_prefix: str = Field(default="processed")


@tool(
    "gmx_pdb2gmx",
    report_params=('forcefield', 'water', 'ignore_hydrogens'),
    description="Generate a GROMACS topology from a structure. Force field and water "
    "model are required — myrmidon never chooses them silently. Reports atom count and "
    "net charge parsed from GROMACS output.",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": "structure"},
                      produces=(Produces("structure", layout_of=new_atoms),
                                Produces("topology"))),
)
def gmx_pdb2gmx(ctx: ToolContext, params: Pdb2gmxParams) -> Observation:
    stage = ctx.workspace.stage("prep")
    structure = resolve_in_ws(ctx, params.structure)
    prefix = stage_output(stage, params.output_prefix).name  # into its own stage
    gro = stage / f"{prefix}.gro"
    top = stage / f"{prefix}.top"
    itp = stage / f"{prefix}_posre.itp"
    args = [
        "pdb2gmx", "-f", str(structure), "-o", str(gro), "-p", str(top),
        "-i", str(itp), "-ff", params.forcefield, "-water", params.water,
    ]
    if params.ignore_hydrogens:
        args.append("-ignh")
    proc = run_gmx(ctx, args, cwd=stage)
    command = list(proc.args)
    if proc.returncode != 0 or not gro.exists():
        advisory = []
        if _NO_ATOMS_RE.search(proc.stderr + proc.stdout):
            advisory.append(Finding(
                id="STRUCTURE_HAS_NO_ATOMS",
                message=f"GROMACS read no atoms from {params.structure}: the file has no "
                "parsable ATOM/HETATM records: no force field, water model or -ignh changes "
                "that",
                suggestion="report the input as corrupt",
            ))
        data = dict(command=command, log_tail=tail(proc.stderr))
        if advisory:
            return refused(advisory, summary=f"pdb2gmx failed (exit {proc.returncode}): the "
                           "input structure contains no atoms", **data)
        why = gmx_error(proc)
        return failed("GMX_PDB2GMX_FAILED", why, summary=f"pdb2gmx failed: {why}", **data)
    n_atoms, box = read_gro_info(gro)
    charge = pdb2gmx_charge(proc.stderr + proc.stdout)
    from myrmidon.engines.structure.prepare import SystemProfile

    gmx_info = ctx.engines.get("gromacs")
    search = [Path(gmx_info.data_dir)] if gmx_info and gmx_info.data_dir else []
    defines_fact = restraint_defines(top, search)
    tc_fact = coupling_groups(top, search)
    defines_list = [d for d in defines_fact.value.split() if d]
    profile = SystemProfile(
        protein_atoms=n_atoms,
        forcefield=params.forcefield,
        restraint_defines=defines_list,
        tc_grps=tc_fact.value,
        **pdb2gmx_decisions(proc.stdout + proc.stderr),
    )
    return Observation(
        ok=True,
        summary=(
            f"Topology generated with {params.forcefield}/{params.water}: "
            f"{n_atoms} atoms, net charge "
            f"{charge if charge is not None else 'not reported by GROMACS'}"
        ),
        command=command,
        artifacts=[
            artifact(ctx, gro, "structure"),
            artifact(ctx, top, "topology"),
        ],
        n_atoms=n_atoms,
        box_nm=box,
        net_charge=charge,
        forcefield=params.forcefield,
        water_model=params.water,
        system_profile=profile.model_dump(exclude_defaults=True),
    )


class EditconfParams(BaseModel):
    structure: str
    box_type: str = Field(description="cubic | triclinic | dodecahedron | octahedron")
    distance_nm: float = Field(
        description="minimum solute-box distance in nm (required — never defaulted)"
    )
    output: str = Field(default="boxed.gro")


@tool(
    "gmx_editconf",
    report_params=('box_type', 'distance_nm'),
    description="Define the simulation box around a structure. The solute-box distance "
    "is required. Warns when the clearance is below 1.0 nm (periodic-image contact risk).",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": "structure"},
                      produces=(Produces("structure", layout_of=preserves("structure")),)),
)
def gmx_editconf(ctx: ToolContext, params: EditconfParams) -> Observation:
    stage = ctx.workspace.stage("prep")
    structure = resolve_in_ws(ctx, params.structure)
    out = stage_output(stage, params.output)
    args = [
        "editconf", "-f", str(structure), "-o", str(out),
        "-c", "-d", str(params.distance_nm), "-bt", params.box_type,
    ]
    proc = run_gmx(ctx, args, cwd=stage)
    command = list(proc.args)
    if proc.returncode != 0 or not out.exists():
        why = gmx_error(proc)
        return failed("GMX_EDITCONF_FAILED", why, summary=f"editconf failed: {why}",
                      command=command, log_tail=tail(proc.stderr))
    n_atoms, box = read_gro_info(out)
    warnings = []
    if params.distance_nm < 1.0:
        warnings.append(
            Finding(
                id="BOX_CLEARANCE_TIGHT",
                message=f"solute-box distance {params.distance_nm} nm < 1.0 nm — with "
                "typical 1.0-1.2 nm cutoffs the solute may see its periodic image",
            )
        )
    return Observation(
        ok=True,
        summary=f"Box defined: {params.box_type}, d = {params.distance_nm} nm, "
        f"box = {box} nm",
        command=command,
        artifacts=[artifact(ctx, out, "structure")],
        findings=warnings,
        n_atoms=n_atoms,
        box_nm=box,
    )


class SolvateParams(BaseModel):
    structure: str
    topology: str
    solvent_coords: str = Field(default="spc216.gro", description="solvent template")
    output: str = Field(default="solvated.gro")


def solvate_gate(ctx: ToolContext, params: SolvateParams):
    """Refuse to solvate a box that is already solvated unless it is said out loud.

    A second solvation shell is not an error GROMACS reports: it wraps thousands of waters
    around a box that is already solvated, and every later step runs on a system many
    times the size that was meant.
    """
    from myrmidon.core.validation import Finding

    warnings: list[Finding] = []
    checked = ["input_files"]
    structure, missing = require_input(ctx, "structure", params.structure)
    if missing:
        return [missing], checked
    reading = water_density(structure)
    count, residue, density = reading.value
    warnings += reading.findings(str(structure))
    if not reading.unread:
        checked.append("already_solvated")
    if density is not None and density > SOLVATED_DENSITY:
        warnings.append(Finding(
            id="SOLVATE_ALREADY_SOLVATED",
            message=f"{params.structure} already holds {count} {residue} molecules, "
            f"{density:.1f} per nm³ of its box: solvating it again wraps a second shell "
            "around it",
            suggestion="the bare solute structure",
        ))
    return warnings, checked


@tool(
    "gmx_solvate",
    report_params=('solvent',),
    description="Solvate the boxed structure. The topology is copied into the stage and "
    "the copy is updated, so the topology you passed is left as the study's starting "
    "point — use the topology artifact this returns for every later step. Reports the "
    "solvent molecule count parsed from GROMACS output.",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": "structure", "topology": "topology"},
                      produces=(Produces("structure"),
                                Produces("topology"))),
)
def gmx_solvate(ctx: ToolContext, params: SolvateParams) -> Observation:
    precheck(ctx, solvate_gate(ctx, params)[0])
    stage = ctx.workspace.stage("prep")
    structure = resolve_in_ws(ctx, params.structure)
    given = resolve_in_ws(ctx, params.topology)
    # solvate rewrites the topology it is given. Edit a copy in this stage rather than the
    # file the study started from: mutating a planted input destroys the starting point
    # the ledger's input hash names.
    consumed = [artifact(ctx, structure, "structure"), artifact(ctx, given, "topology")]
    topology = stage_topology(stage, given)
    out = stage_output(stage, params.output)
    args = [
        "solvate", "-cp", str(structure), "-cs", params.solvent_coords,
        "-o", str(out), "-p", str(topology),
    ]
    proc = run_gmx(ctx, args, cwd=stage)
    command = list(proc.args)
    if proc.returncode != 0 or not out.exists():
        why = gmx_error(proc)
        return failed("GMX_SOLVATE_FAILED", why, summary=f"solvate failed: {why}",
                      command=command, log_tail=tail(proc.stderr))
    n_atoms, box = read_gro_info(out)
    n_solvent = solvent_added(proc.stderr + proc.stdout)
    return Observation(
        ok=True,
        summary=f"Solvated: {n_solvent if n_solvent is not None else '?'} solvent "
        f"molecules, {n_atoms} atoms total",
        command=command,
        inputs=consumed,
        artifacts=[
            artifact(ctx, out, "structure"),
            artifact(ctx, topology, "topology"),
        ],
        n_atoms=n_atoms,
        n_solvent=n_solvent,
        box_nm=box,
    )


class GenionParams(BaseModel):
    structure: str | None = Field(
        default=None, description="the solvated structure (gmx_solvate's): genion's run "
        "input is built from it with the gromacs.genion template. Give this or tpr")
    tpr: str | None = Field(default=None, description="a run input already made for genion; "
                            "leave unset to give structure instead")
    topology: str = Field(description="the solvated topology gmx_solvate returned")
    output: str = Field(default="ionized.gro")
    neutralize: bool = Field(default=True)
    concentration_mol_l: float | None = Field(
        default=None, description="add ions to this concentration (mol/l)"
    )
    positive_ion: str = Field(default="NA")
    negative_ion: str = Field(default="CL")
    replace_group: str = Field(default="SOL", description="the group of solvent molecules "
                               "replaced, named as the molecule [ molecules ] lists them")
    index: str | None = Field(default=None, description="an index holding replace_group, "
                              "when it is not a default group (the bulk water apart from "
                              "crystal waters kept before a ligand)")

    @model_validator(mode="after")
    def _one_input(self) -> GenionParams:
        if (self.structure is None) == (self.tpr is None):
            raise ValueError("give structure (the solvated .gro; genion's run input is built "
                             "from it) or tpr (one already made), not both and not neither")
        return self


@tool(
    "gmx_genion",
    report_params=('neutralize', 'concentration_mol_l', 'positive_ion', 'negative_ion'),
    description="Replace solvent molecules with ions to neutralize and/or reach a target "
    "concentration. The topology is copied into the stage and the copy is updated — use "
    "the topology artifact this returns for every later step. Reports ion counts parsed "
    "from GROMACS output.",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"tpr": "tpr", "structure": "structure",
                                "topology": "topology", "index": "index"},
                      produces=(Produces("structure"),
                                Produces("topology"))),
)
def gmx_genion(ctx: ToolContext, params: GenionParams) -> Observation:
    stage = ctx.workspace.stage("prep")
    given = resolve_in_ws(ctx, params.topology)
    built = []
    if params.tpr is not None:
        tpr = resolve_in_ws(ctx, params.tpr)
    else:
        tpr, built, failed = _genion_run_input(ctx, stage, params.structure, given)
        if failed is not None:
            return failed
    # genion rewrites the topology too — see gmx_solvate
    consumed = [artifact(ctx, tpr, "tpr"), artifact(ctx, given, "topology")]
    topology = stage_topology(stage, given)
    out = stage_output(stage, params.output)
    args = [
        "genion", "-s", str(tpr), "-o", str(out), "-p", str(topology),
        "-pname", params.positive_ion, "-nname", params.negative_ion,
    ]
    if params.neutralize:
        args.append("-neutral")
    if params.concentration_mol_l is not None:
        args += ["-conc", str(params.concentration_mol_l)]
    if params.index:
        args += ["-n", str(resolve_in_ws(ctx, params.index))]
    proc = run_gmx(ctx, args, cwd=stage, stdin=params.replace_group + "\n")
    command = list(proc.args)
    if proc.returncode != 0 or not out.exists():
        # genion rewrites -p before it writes -o; GROMACS keeps the prior version as
        # #name.N#. If one is there, the topology this call used is not the one it was
        # given any more, and a retry against it adds a second round of ions.
        backups = sorted(stage.glob(f"#{topology.name}.*#"))
        advisory = []
        if backups:
            advisory.append(Finding(
                id="GENION_TOPOLOGY_ALREADY_EDITED",
                message=f"genion failed after rewriting {topology.name} "
                f"({len(backups)} GROMACS backup(s): {backups[-1].name}): a retry on it adds "
                "ions on top of those already counted",
                suggestion=f"the original topology ({params.topology}) or {backups[-1].name}",
            ))
        why = gmx_error(proc)
        return failed("GMX_GENION_FAILED", why,
                      advisory[0].suggestion if advisory else "",
                      summary=f"genion failed: {why}"
                      + (f" after editing {topology.name}" if advisory else ""),
                      command=command, log_tail=tail(proc.stderr), findings=advisory)
    n_atoms, box = read_gro_info(out)
    n_pos, n_neg = ions_added(proc.stderr + proc.stdout)
    return Observation(
        ok=True,
        summary=f"Ions added: +{n_pos if n_pos is not None else '?'} / "
        f"-{n_neg if n_neg is not None else '?'}; {n_atoms} atoms total",
        command=command,
        inputs=consumed,
        artifacts=[
            *built,
            artifact(ctx, out, "structure"),
            artifact(ctx, topology, "topology"),
        ],
        n_atoms=n_atoms,
        n_ions_positive=n_pos,
        n_ions_negative=n_neg,
        box_nm=box,
    )


def _genion_run_input(ctx: ToolContext, stage: Path, structure: str, topology: Path):
    """(the .tpr genion reads, its artifacts, a failed observation or None)."""
    from myrmidon.engines.gromacs.run import grompp_warnings

    tpr, files, proc = genion_run_input(ctx, stage, resolve_in_ws(ctx, structure), topology)
    if tpr is None:
        why = gmx_error(proc)
        return None, [], failed(
            "GROMPP_FAILED", why, summary=f"grompp could not make genion's run input from "
            f"{structure} and {ctx.workspace.relpath(topology)}: {why}",
            command=list(proc.args), findings=grompp_warnings(proc.stderr),
            log_tail=tail(proc.stderr, 30))
    return tpr, [artifact(ctx, path, role) for path, role in files], None
