"""A deposited PDB file read into atoms, with one alternate location per atom, and the system's
physical facts read from them (``SystemProfile``)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection
from pathlib import Path

import httpx
from pydantic import AliasChoices, BaseModel, Field, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import AtomMapping, Contract, MappedAtoms, Produces, new_atoms
from myrmidon.core.evidence import SelectedLigand, StructurePreparation
from myrmidon.core.manifest import spans
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.provenance import CALL_EVENT, CALL_INPUTS
from myrmidon.core.tool import ToolContext, recorded
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.inputs import resolve_in_ws, stage_output
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure import gro
from myrmidon.errors import MyrmidonError
from myrmidon.knowledge.chemistry import water_names
from myrmidon.knowledge.databases import ccd_facts


class ComponentFiles(BaseModel):
    """A component of a system by its files: coordinates, molecule, restraints."""

    structure: str = Field(description="its coordinates (.gro) in the system's frame: "
                           "ligand_parametrize's structure")
    itp: str = Field(validation_alias=AliasChoices("itp", "parameters"),
                     description="its molecule (.itp), also spelled parameters: "
                     "ligand_parametrize's, or one built outside (a metal centre, a cofactor)")
    restraints: str | None = Field(
        default=None, description="its heavy atoms' [ position_restraints ], numbered within "
        "it; null takes those the call that wrote its .itp recorded beside it "
        "(ligand_parametrize's), and leaves it unrestrained when none did")
    restraints_define: str | None = Field(
        default=None, description="the define that switches them on (default "
        "POSRES_<MOLECULE>, as ligand_parametrize reports it)")


#: what a component's files are read as
COMPONENT_FILE_KINDS = {"structure": "structure", "itp": "itp", "restraints": "position_restraints"}


class PdbAtom(BaseModel):
    """One atom record of a structure, whatever format it was read from."""

    record: str  # ATOM or HETATM
    serial: int
    #: One-based row before alternate selection, filtering and renaming.
    source_row: int | None = Field(default=None, exclude=True)
    created: bool = Field(default=False, exclude=True)
    site_label: str = Field(default="", exclude=True)
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    element: str
    #: chemical segment in input order; TER/subchain boundaries can repeat a chain id
    segment: int = 0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    occupancy: float = 1.0
    bfactor: float = 0.0
    #: whether the file stated the element, or it was read off the atom's name
    element_stated: bool = True

    @property
    def residue(self) -> tuple[str, int, str]:
        return (self.chain, self.resseq, self.icode)

    @property
    def xyz(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @property
    def line(self) -> str:
        """The atom as a PDB record (``pdb_atom_line``)."""
        return pdb_atom_line(self.serial, self.name, self.resname, self.chain, self.resseq,
                             self.icode, self.xyz, self.element, record=self.record,
                             altloc=self.altloc, occupancy=self.occupancy,
                             bfactor=self.bfactor, stated=self.element_stated)


def _number(text: str, default: float | None, *, required: bool = False) -> Reading:
    reading = Reading(default)
    if not text.strip() and not required:
        return reading
    try:
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("nonfinite number")
        reading.value = value
    except ValueError:
        reading.skip("numeric field", text, "expected a finite number")
    return reading


def parse_pdb_atoms(text: str) -> Reading[tuple[list[PdbAtom], int, list[str]]]:
    """(ATOM/HETATM records of the first model, the number of models, CONECT lines).

    Read here rather than by gemmi, which reads malformed coordinate text as 0.0: a row
    that cannot be read must reach the caller as unread evidence, not as an atom at the
    origin."""
    atoms: list[PdbAtom] = []
    conect: list[str] = []
    models = 0
    reading = Reading((atoms, 1, conect))
    in_first = True
    segment = 0
    after_ter = False
    for line in text.splitlines():
        record = line[:6].strip()
        if record == "MODEL":
            models += 1
            in_first = models == 1
        elif record == "ENDMDL":
            in_first = False
        elif record == "CONECT":
            conect.append(line)
        elif record == "TER" and in_first:
            after_ter = True
        elif record in ("ATOM", "HETATM") and in_first:
            original = line
            line = line.ljust(80)
            try:
                serial = int(line[6:11])
                resseq = int(line[22:26])
            except ValueError:
                reading.skip(record, original, "invalid atom serial or residue identifier")
                continue
            fields = {"x": _number(line[30:38], 0.0, required=True),
                      "y": _number(line[38:46], 0.0, required=True),
                      "z": _number(line[46:54], 0.0, required=True),
                      "occupancy": _number(line[54:60], 1.0),
                      "bfactor": _number(line[60:66], 0.0)}
            invalid = [key for key, value in fields.items() if value.unread]
            if invalid:
                reading.skip(record, original, "invalid coordinate or numeric field: "
                             + ", ".join(invalid))
                continue
            name = line[12:16].strip()
            chain = line[21].strip()
            if atoms and (after_ter or chain != atoms[-1].chain):
                segment += 1
            after_ter = False
            element = line[76:78].strip() or name.lstrip("0123456789")[:1]
            atoms.append(PdbAtom(record=record, serial=serial, name=name, source_row=len(atoms) + 1,
                                 altloc=line[16].strip(), resname=line[17:21].strip(),
                                 chain=chain, resseq=resseq, segment=segment,
                                 icode=line[26].strip(), element=element.upper(),
                                 **{key: value.value for key, value in fields.items()},
                                 element_stated=bool(line[76:78].strip())))
    reading.value = (atoms, max(models, 1), conect)
    return reading


class LinkedAtom(BaseModel):
    """A link endpoint in deposited author identifiers, before selection or renumbering."""

    chain: str
    resseq: int
    icode: str = ""
    resname: str
    name: str
    altloc: str = ""

    def matches(self, atom: PdbAtom) -> bool:
        return (self.chain == atom.chain and self.resseq == atom.resseq
                and self.icode == atom.icode and self.resname == atom.resname
                and self.name == atom.name and (not self.altloc or self.altloc == atom.altloc))


class DepositLink(BaseModel):
    first: LinkedAtom
    second: LinkedAtom
    kind: str


class Deposit(BaseModel):
    """What a deposited file states besides its first model's atoms."""

    models: int = 1
    first_model: int = 1
    source_atoms: int = 0
    conect: list[str] = Field(default_factory=list)
    links: list[DepositLink] = Field(default_factory=list)
    #: residue label ("A:LYS141") -> the atoms the deposit says it did not observe
    missing: dict[str, list[str]] = Field(default_factory=dict)
    #: chain, author residue number, insertion code, residue name, for the first model
    missing_residues: list[tuple[str, int, str, str]] = Field(default_factory=list)
    experimental_ph: float | None = None
    resolution_a: float | None = None


def read_structure_atoms(path: Path) -> Reading[tuple[list[PdbAtom], Deposit]]:
    """A deposited structure's first model as atom records, and what its header states: a
    .pdb's own records, an mmCIF's (.cif) through gemmi, any chain id and serial kept as
    deposited. Raises ImportError for an mmCIF file when gemmi is not installed."""
    if path.suffix.lower() in (".cif", ".mmcif"):
        return _read_mmcif(path)
    text = path.read_text(errors="replace")
    atom_read = parse_pdb_atoms(text)
    atoms, models, conect = atom_read.value
    ph = resolution = None
    model = re.search(r"^MODEL\s+(\d+)", text, re.MULTILINE)
    links = []
    reading = Reading((atoms, Deposit()), atom_read.unread)
    try:
        import gemmi

        st = gemmi.read_structure(str(path))
        links = _deposit_links(st)
        ph = next((c.ph for c in st.meta.crystals if not math.isnan(c.ph)), None)
        resolution = st.resolution or None
    except (ImportError, RuntimeError, ValueError) as exc:
        reading.skip("structure metadata", str(path), str(exc), file=str(path))
    serials = {a.serial: a for a in atoms}
    for line in conect:
        try:
            ids = [int(line[i:i + 5]) for i in range(6, len(line), 5)
                   if line[i:i + 5].strip()]
        except ValueError:
            reading.skip("CONECT", line, "invalid atom serial", file=str(path))
            continue
        if len(ids) < 2:
            continue
        for other in ids[1:]:
            if ids[0] in serials and other in serials:
                links.append(DepositLink(
                    first=LinkedAtom.model_validate(serials[ids[0]].model_dump()),
                    second=LinkedAtom.model_validate(serials[other].model_dump()), kind="CONECT"))
    reading.value = (atoms, Deposit(models=models, first_model=int(model[1]) if model else 1,
                                    source_atoms=len(atoms), conect=conect, links=links,
                                    missing=remark_missing_atoms(text),
                                    missing_residues=remark_missing_residues(text),
                                    experimental_ph=ph, resolution_a=resolution))
    return reading


def _deposit_links(structure) -> list[DepositLink]:
    def endpoint(address) -> LinkedAtom:
        return LinkedAtom(chain=address.chain_name, resseq=address.res_id.seqid.num,
                          icode=address.res_id.seqid.icode.strip(),
                          resname=address.res_id.name, name=address.atom_name,
                          altloc=address.altloc.strip("\x00 "))

    return [DepositLink(first=endpoint(c.partner1), second=endpoint(c.partner2),
                        kind=c.type.name) for c in structure.connections]


def _read_mmcif(path: Path) -> Reading[tuple[list[PdbAtom], Deposit]]:
    import gemmi

    block = gemmi.cif.read(str(path)).sole_block()
    # Tag the in-memory rows before Gemmi groups interleaved residues. Deposited
    # ids can have different spellings for the same integer serial.
    ids = block.find_values("_atom_site.id")
    deposited = [gemmi.cif.as_string(value) for value in ids]
    for i in range(len(ids)):
        ids[i] = str(i + 1)
    st = gemmi.make_structure_from_block(block)
    sites = block.find("_atom_site.", ["id", "label_asym_id", "label_comp_id",
                                       "label_seq_id", "label_atom_id"])
    atoms: list[PdbAtom] = []
    segment = -1
    previous = None
    for chain_index, chain in enumerate(st[0] if len(st) else []):
        for res in chain:
            identity = (chain_index, res.subchain)
            if identity != previous:
                segment += 1
                previous = identity
            for a in res:
                row = a.serial if 1 <= a.serial <= len(deposited) else None
                identifier = deposited[row - 1] if row else ""
                label = ""
                if row and sites:
                    site = sites[row - 1]
                    label = f"{site.str(1)}:{site.str(2)}{site.str(3)}.{site.str(4)}"
                atoms.append(PdbAtom(
                    source_row=row, site_label=label,
                    record="HETATM" if res.het_flag == "H" else "ATOM",
                    serial=int(identifier) if identifier.isdecimal() else 0,
                    name=a.name, altloc=a.altloc if a.altloc != "\x00" else "",
                    resname=res.name, chain=chain.name, resseq=res.seqid.num, segment=segment,
                    icode=res.seqid.icode.strip(), element=a.element.name.upper(),
                    x=a.pos.x, y=a.pos.y, z=a.pos.z, occupancy=a.occ, bfactor=a.b_iso))
    ph = block.find_value("_exptl_crystal_grow.pH")
    resolution = (Reading(st.resolution) if st.resolution else
                  _number(block.find_value("_refine.ls_d_res_high") or "", 0))
    ph_read = _number(ph, None) if ph not in (None, "?", ".") else Reading(None)
    missing: dict[str, list[str]] = {}
    for row in block.find("_pdbx_unobs_or_zero_occ_atoms.", [
            "auth_asym_id", "auth_comp_id", "auth_seq_id", "?PDB_ins_code", "auth_atom_id",
            "?occupancy_flag"]):
        if row.has(5) and row[5] != "1":
            continue  # an atom of zero occupancy, which the model holds
        icode = row[3] if row.has(3) and row[3] not in "?." else ""
        missing.setdefault(f"{row[0]}:{row[1]}{row[2]}{icode}", []).append(
            gemmi.cif.as_string(row[4]))
    missing_residues = []
    residue_read = Reading(missing_residues)
    for row in block.find("_pdbx_unobs_or_zero_occ_residues.", [
            "auth_asym_id", "auth_comp_id", "auth_seq_id", "?PDB_ins_code",
            "?PDB_model_num", "?occupancy_flag", "?polymer_flag"]):
        if ((row.has(4) and row[4] not in ("1", "?", "."))
                or (row.has(5) and row[5] != "1")
                or (row.has(6) and row[6] != "Y")):
            continue
        try:
            number = int(row[2])
        except ValueError:
            residue_read.skip("missing residues", " ".join(row), "invalid residue number")
            continue
        icode = row[3] if row.has(3) and row[3] not in ("?", ".") else ""
        missing_residues.append((gemmi.cif.as_string(row[0]), number, icode,
                                 gemmi.cif.as_string(row[1])))
    reading = Reading((atoms, Deposit(models=max(len(st), 1), missing=missing,
                                      first_model=st[0].num if len(st) else 1,
                                      source_atoms=len(deposited) or len(atoms),
                                      links=_deposit_links(st),
                                      missing_residues=missing_residues,
                                      experimental_ph=ph_read.value,
                                      resolution_a=resolution.value or None)), residue_read.unread)
    for section, result in [("experimental pH", ph_read), ("resolution", resolution)]:
        for unread in result.unread:
            reading.skip(section, unread.first_row, unread.reason, file=str(path))
    return reading


CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def hetero_chain_ids(names: list[str], used: set[str]) -> dict[str, str]:
    """A chain id of its own for each kept heteroatom residue name, none the file uses.
    pdb2gmx types a chain by its residues and refuses one that mixes a polymer with an ion
    or a water, so what is kept beside the macromolecule is written as chains of its own."""
    free = [c for c in CHAIN_IDS if c not in used]
    if len(names) > len(free):
        raise MyrmidonError(f"the file uses {len(used)} chain ids and leaves {len(free)} for "
                            f"{len(names)} kept residue names; keep fewer")
    return dict(zip(names, free, strict=False))


def pdb_records(polymer: list[PdbAtom], hetero: list[PdbAtom], chains: dict[str, str],
                header: str, *, end_after: set[tuple[str, int, str]] | None = None,
                source_rows: list[int | None] | None = None) -> str:
    """The macromolecule file: each polymer chain closed by TER, then each kept heteroatom
    residue name as a chain of its own, its residues numbered from 1, closed by TER. The
    numbering is the new chain's: two kept residues of one name from two selected chains
    may share a deposited number, and pdb2gmx would read them as one residue. Serials run
    from 1 in the order written."""
    lines = [header]
    written = 0

    def record(a: PdbAtom, **update) -> str:
        nonlocal written
        written += 1
        if source_rows is not None:
            source_rows.append(a.source_row)
        return a.model_copy(update={"serial": written, **update}).line

    for i, a in enumerate(polymer):
        lines.append(record(a))
        if (i + 1 == len(polymer) or polymer[i + 1].chain != a.chain
                or polymer[i + 1].segment != a.segment
                or (a.residue in (end_after or set())
                    and polymer[i + 1].residue != a.residue)):
            lines.append("TER")
    for name, chain in chains.items():
        numbers: dict[tuple, int] = {}
        for a in (a for a in hetero if a.resname == name):
            n = numbers.setdefault(a.residue, len(numbers) + 1)
            lines.append(record(a, chain=chain, resseq=n, icode=""))
        lines.append("TER")
    return "\n".join([*lines, "END"]) + "\n"


def pdb_atom_line(serial: int, name: str, resname: str, chain: str, resseq: int,
                  icode: str, xyz: tuple[float, float, float], element: str, *,
                  record: str = "ATOM", altloc: str = "", occupancy: float = 1.0,
                  bfactor: float = 0.0, stated: bool = True) -> str:
    """An atom record in the PDB's columns: a name shorter than four characters of a
    one-letter element starts in column 14; a residue name of four characters runs into
    column 21, where GROMACS reads it. ``stated`` false leaves the element column blank,
    as the file it came from left it. Written here rather than by gemmi, which cuts
    GROMACS's four-character residue names (HISD, HISE, LYSH) to three."""
    field = f" {name:<3s}" if len(name) < 4 and len(element) == 1 else f"{name:<4s}"
    x, y, z = xyz
    return (f"{record:<6s}{serial % 100000:5d} {field}{altloc or ' ':1s}{resname:>3s}"
            f"{' ' if len(resname) <= 3 else ''}{chain:1s}{resseq:4d}"
            f"{icode or ' ':1s}   {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bfactor:6.2f}"
            f"          {element if stated else '':>2s}")


def build_missing_atoms(polymer: list[PdbAtom], serial: int = 0, *,
                        end_after: set[tuple[str, int, str]] | None = None
                        ) -> tuple[list[PdbAtom], dict[str, list[str]]]:
    """The polymer with the heavy atoms its residues lack built in, and what was built per
    residue (``"A:LYS141"``), read from the atoms written. PDBFixer places each from the
    residue's template and relaxes the new atoms against the fixed rest; missing residues and
    hydrogens are not built. New records continue from ``serial`` and carry the residue's
    deposited name. Raises ImportError when PDBFixer is not installed."""
    import io

    from openmm import unit
    from pdbfixer import PDBFixer

    def key(res) -> tuple[str, int, str]:
        return (res.chain.id.strip(), int(res.id), res.insertionCode.strip())

    fixer = PDBFixer(pdbfile=io.StringIO(
        pdb_records(polymer, [], {}, "REMARK", end_after=end_after)))
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    wanted = {key(r): {a.name for a in atoms} for r, atoms in fixer.missingAtoms.items()}
    if not wanted:
        return polymer, {}
    fixer.addMissingAtoms()
    resnames = {a.residue: a.resname for a in polymer}
    serial = max([serial, *(a.serial for a in polymer)])
    built: dict[tuple, list[PdbAtom]] = {}
    for res in fixer.topology.residues():
        k = key(res)
        for atom in res.atoms():
            if atom.name not in wanted.get(k, ()) or k not in resnames:
                continue
            serial += 1
            x, y, z = fixer.positions[atom.index].value_in_unit(unit.angstrom)
            built.setdefault(k, []).append(PdbAtom(
                record="ATOM", serial=serial, name=atom.name, altloc="", created=True,
                resname=resnames[k], chain=k[0], resseq=k[1], icode=k[2],
                element=atom.element.symbol.upper(), x=x, y=y, z=z))
    out: list[PdbAtom] = []
    names: dict[str, list[str]] = {}
    for i, a in enumerate(polymer):
        out.append(a)
        if (i + 1 == len(polymer) or polymer[i + 1].residue != a.residue) \
                and a.residue in built:
            new = built.pop(a.residue)
            out.extend(b.model_copy(update={"segment": a.segment}) for b in new)
            names[f"{a.chain}:{a.resname}{a.resseq}{a.icode}"] = [b.name for b in new]
    return out, names


#: REMARK 470 rows after the optional model number: residue, chain, number (may be
#: negative, may run into the chain from 1000 on), insertion code, then the atoms
_REMARK_470 = re.compile(r"^\s*(?:\d+\s+)?([A-Z0-9]{1,3})\s+(\S)\s*(-?\d+)([A-Z]?)\s+(.+)$")


def remark_missing_atoms(text: str) -> dict[str, list[str]]:
    """What the deposit's REMARK 470 says residues lack (``"A:LYS141"``)."""
    out: dict[str, list[str]] = {}
    for ln in text.splitlines():
        m = _REMARK_470.match(ln[10:]) if ln.startswith("REMARK 470") else None
        if m:
            out[f"{m.group(2)}:{m.group(1)}{int(m.group(3))}{m.group(4)}"] = m.group(5).split()
    return out


def resolve_altlocs(atoms: list[PdbAtom], keep: str) -> tuple[list[PdbAtom], int, list[str]]:
    """(atoms with one location each, atoms that had alternates, residues whose alternates
    lack ``keep``). The kept record's altloc column is blanked."""
    alternates: dict[tuple, set[str]] = {}
    for a in atoms:
        if a.altloc:
            alternates.setdefault((*a.residue, a.name), set()).add(a.altloc)
    lacking = sorted({f"{k[0]}:{k[1]}{k[2]}" for k, locs in alternates.items()
                      if keep not in locs})
    out = []
    for a in atoms:
        if not a.altloc:
            out.append(a)
        elif a.altloc == keep:
            out.append(a.model_copy(update={"altloc": ""}))
    return out, len(alternates), lacking


def selection_finding(fid: str, message: str, suggestion: str,
                      needs: list[str]) -> Finding:
    return Precondition(id=fid, message=message,
                        suggestion=suggestion, needs=needs)


def ligand_instances(atoms: list[PdbAtom], chains: list[str], names: list[str],
                     one: tuple[str, str | None, int | None] | None
                     ) -> tuple[list[list[PdbAtom]], tuple[str, Finding] | None]:
    """Each ligand copy's atoms: the one copy ``one`` names (residue name, chain, number),
    then every copy of each of ``names`` in the kept chains; or (summary, finding) when one
    is not there or ``one`` names several."""
    hets = sorted({a.resname for a in atoms if a.record == "HETATM"} - water_names())

    def absent(name: str, param: str) -> tuple[str, Finding]:
        return (f"no residue {name}", selection_finding(
            "STRUCTURE_LIGAND_NOT_FOUND", f"no residue named {name!r} matches"
            + (f" in chains {chains}" if param == "ligands" else "")
            + f"; the file's heteroatom residues are {hets}",
            f"name one of them in {param}", [param]))

    out: list[list[PdbAtom]] = []
    if one is not None:
        name, chain, resid = one
        copies = sorted({a.residue for a in atoms if a.resname == name
                         and (chain is None or a.chain == chain)
                         and (resid is None or a.resseq == resid)})
        if not copies:
            return [], absent(name, "ligand")
        if len(copies) > 1:
            listed = ", ".join(f"chain {c} resid {r}{i}" for c, r, i in copies)
            return [], (f"{len(copies)} copies of {name}", selection_finding(
                "STRUCTURE_LIGAND_AMBIGUOUS",
                f"{name} occurs {len(copies)} times ({listed}); ligand is one copy",
                "name one with ligand_chain and ligand_resid, or every copy in ligands",
                ["ligand_chain", "ligand_resid"]))
        out.append([a for a in atoms if a.residue == copies[0] and a.resname == name])
    for name in names:
        copies = sorted({a.residue for a in atoms if a.resname == name and a.chain in chains})
        if not copies:
            return [], absent(name, "ligands")
        out += [[a for a in atoms if a.residue == c and a.resname == name] for c in copies]
    return out, None


def write_component(stage: Path, code: str, entry: dict) -> dict | None:
    """Write one complete dictionary reference form through the ligand sidecar writer."""
    rows = entry.get("atoms") or []
    if not rows or not entry.get("ideal_coordinates_complete", True):
        return None
    if any(len(a) != 6 or any(v is None or not math.isfinite(v) for v in a[3:]) for a in rows):
        return None
    names = {a[0]: i for i, a in enumerate(rows, 1)}
    if len(names) != len(rows) or any(x not in names or y not in names
                                    for x, y, _ in entry.get("bonds", [])):
        return None
    if len(code) > 4 or len(rows) > 99999 or any(len(a[0]) > 4 for a in rows):
        raise ValueError("the component's atom or residue identifiers exceed the PDB format")
    atoms = [PdbAtom(record="HETATM", serial=i, name=name, altloc="", resname=code,
                     chain="A", resseq=1, icode="", element=element, x=x, y=y, z=z)
             for i, (name, element, charge, x, y, z) in enumerate(rows, 1)]
    adjacency: dict[int, list[int]] = {}
    for first, second, order in entry.get("bonds", []):
        # CONECT carries connectivity; aromatic/unknown order stays in the CCD sidecar.
        count = order if order in (1, 2, 3) else 1
        adjacency.setdefault(names[first], []).extend([names[second]] * count)
        adjacency.setdefault(names[second], []).extend([names[first]] * count)
    conect = ["CONECT" + "".join(f"{i:5d}" for i in [first, *neighbours])
              for first, neighbours in adjacency.items()]
    return write_instances(stage, [atoms], conect, {code: entry}, f"ccd:{code}:ideal",
                           written_by="fetch_pdb")[0]


#: said after a ligand's deposited contacts: what a distance does not show
CONTACTS_ARE_NOT_STATES = "A distance is not evidence for a protonation state."
#: the distance within which a ligand's deposited contacts are listed, and how many
POCKET_CUTOFF_A = 3.5
POCKET_CONTACTS = 6


def heteroatom(atom: PdbAtom) -> bool:
    """A heavy atom other than carbon: what a ligand's deposited contacts are looked for on."""
    return atom.element not in ("C", "H", "D")


def pocket_contacts(ligand_atoms: list[PdbAtom], all_atoms: list[PdbAtom],
                    cutoff_a: float = POCKET_CUTOFF_A,
                    kept: Collection[tuple[str, int, str]] = ()) -> list[dict]:
    """The closest contacts, as deposited, between a ligand copy's heavy atoms other than
    carbon and those of the residues around it (polymer, cofactors and ions; neither water
    nor the copy itself): up to ``POCKET_CONTACTS`` pairs within ``cutoff_a`` angstrom,
    nearest first, each with ``kept``, whether the selection keeps the partner's residue
    (``kept`` holds residue keys). Geometry only: a distance is not evidence for a
    protonation state."""
    mine = [a for a in ligand_atoms if heteroatom(a)]
    own = {(a.resname, a.residue) for a in ligand_atoms}
    waters = water_names()
    around = [a for a in all_atoms if heteroatom(a) and a.resname not in waters
              and (a.resname, a.residue) not in own]
    if not mine or not around:
        return []
    pairs = sorted((d, i, j) for i, found in enumerate(
        _within([b.xyz for b in around], [a.xyz for a in mine], cutoff_a)) for d, j in found)
    return [{"ligand_atom": mine[i].name.strip(),
             "partner": f"{_residue_label(around[j])}:{around[j].name.strip()}",
             "distance_a": round(d, 2), "kept": around[j].residue in kept}
            for d, i, j in pairs[:POCKET_CONTACTS]]


def write_instances(stage: Path, instances: list[list[PdbAtom]], conect: list[str],
                    facts: dict[str, dict], source: str,
                    chain_ids: dict[str, str] | None = None,
                    *, written_by: str = "structure_select",
                    deposit_atoms: list[PdbAtom] | None = None,
                    kept: Collection[tuple[str, int, str]] = ()
                    ) -> list[dict]:
    """Each ligand copy as ``<resname>_<chain><resid>.pdb`` (its deposited labels; ``_2``,
    ``_3``… after it where another selection wrote other atoms under that name) with the
    CONECT rows among its own atoms, numbered from 1, its chain written as ``chain_ids``
    maps it, and a sidecar beside it holding the dictionary's facts of its residue code;
    one record per copy: its label, file, atom and hydrogen counts, its heavy atoms beside
    the dictionary's, what its ``state`` says of the file itself (its atoms as deposited
    and, given the deposit's atoms, the copy's ``pocket_contacts`` there; ``kept``: the
    residue keys the selection keeps), and ``facts``: what was read, each with its source.
    No protonation, tautomer or charge state is computed here: the state a copy takes is
    given to its parametrisation."""
    from collections import Counter

    from myrmidon.knowledge.databases import formula_counts

    out = []
    for inst in instances:
        a0 = inst[0]
        name = f"{a0.resname}_{a0.chain}{a0.resseq}{a0.icode}.pdb"
        serials = {a.serial: i for i, a in enumerate(inst, start=1)}
        bonds = []
        for ln in conect:  # an atom's bonds to atoms of this copy; one to elsewhere dropped
            ids = [int(ln[i:i + 5]) for i in range(6, len(ln.rstrip()), 5)
                   if ln[i:i + 5].strip().isdigit()]
            inside = [n for n in ids[1:] if n in serials]
            if ids and ids[0] in serials and inside:
                bonds.append("CONECT" + "".join(f"{serials[n]:5d}" for n in [ids[0], *inside]))
        text = "\n".join([
            *(a.model_copy(update={"serial": serials[a.serial], "chain": (
                chain_ids or {}).get(a.chain, a.chain)}).line for a in inst),
            *bonds, "END"]) + "\n"
        # another selection's copy under the same label keeps its file and sidecar
        stem, n = name.removesuffix(".pdb"), 1
        while (stage / name).exists() and (stage / name).read_text() != text:
            n += 1
            name = f"{stem}_{n}.pdb"
        (stage / name).write_text(text)
        heavy = Counter(a.element for a in inst if a.element not in ("H", "D"))
        ccd = facts.get(a0.resname) or {}
        dictionary = formula_counts(ccd.get("formula") or "")
        record = {
            "label": f"{a0.chain}:{a0.resname}{a0.resseq}{a0.icode}", "file": name,
            "resname": a0.resname, "chain": a0.chain, "resid": a0.resseq,
            "atoms": len(inst), "hydrogens": sum(a.element in ("H", "D") for a in inst),
            "heavy_atoms": sum(heavy.values()),
            "ccd_heavy_atoms": sum(n for el, n in dictionary.items() if el not in ("H", "D")),
            "ccd": ccd}
        record["state"] = {
            "deposited": {"heavy_atoms": record["heavy_atoms"], "hydrogens": record["hydrogens"],
                          "source": source}}
        facts_read = [f"{record['label']} as deposited in {source}: {record['heavy_atoms']} "
                      f"heavy atoms, {record['hydrogens']} hydrogens."]
        if ccd.get("name"):
            facts_read.append(f"The PDB's chemical dictionary names {a0.resname}: "
                              f"{ccd['name']}, {ccd.get('formula')}, charge "
                              f"{ccd.get('reference_charge')} as it draws it.")
        if deposit_atoms is not None:
            record["state"]["pocket_contacts"] = {
                "cutoff_a": POCKET_CUTOFF_A,
                "looked_for": any(heteroatom(a) for a in inst),
                "contacts": pocket_contacts(inst, deposit_atoms, kept=kept)}
            facts_read += contact_facts(record["state"]["pocket_contacts"], source)
        (stage / (name + ".myrmidon.json")).write_text(json.dumps(
            {**record, "source": source, "written_by": written_by}, indent=1))
        out.append({**record, "facts": facts_read})
    return out


def contact_facts(pocket: dict, source: str) -> list[str]:
    """A ligand copy's deposited contacts as sentences of fact, each a distance between two
    named atoms and whether the selection keeps the partner, ending with
    ``CONTACTS_ARE_NOT_STATES``; geometry only, no verdict."""
    if not pocket["looked_for"]:
        return [f"In {source} no contacts were looked for: the copy has no atom other than "
                "carbon."]
    if not pocket["contacts"]:
        return [f"In {source} no atom other than carbon of another residue lies within "
                f"{pocket['cutoff_a']:g} Å of the copy's."]
    return [*(f"In {source}, as bound, {c['ligand_atom']} lies {c['distance_a']:.2f} Å from "
              f"{c['partner']}" + ("." if c["kept"] else ", which the selection does not keep.")
              for c in pocket["contacts"]), CONTACTS_ARE_NOT_STATES]


def ligand_bond_findings(polymer: list[PdbAtom], ligands: list[PdbAtom],
                         deposit: Deposit) -> list[Finding]:
    """Report deposited connections that cross the selected ligand/polymer boundary."""
    findings = []
    seen = set()
    for link in deposit.links:
        if link.kind == "Hydrog":
            continue
        for first, second in ((link.first, link.second), (link.second, link.first)):
            left = next((a for a in polymer if first.matches(a)), None)
            right = next((a for a in ligands if second.matches(a)), None)
            if left is None or right is None:
                continue
            labels = tuple(_residue_label(a) + f":{a.name}" +
                           (f"@{a.altloc}" if a.altloc else "") for a in (left, right))
            if labels in seen:
                continue
            seen.add(labels)
            findings.append(Finding(
                id="STRUCTURE_LIGAND_BONDED",
                message=f"deposit records a {link.kind} connection between polymer atom "
                        f"{labels[0]} and ligand atom {labels[1]}",
                means="separate ligand parameters do not describe this connection",
                details={"polymer_atom": labels[0], "ligand_atom": labels[1],
                         "connection_type": link.kind}))
    return findings


def remark_missing_residues(text: str) -> list[tuple[str, int, str, str]]:
    """REMARK 465 residue rows for the first model; headings are not residue rows."""
    residues = []
    for line in text.splitlines():
        if not line.startswith("REMARK 465"):
            continue
        match = re.fullmatch(r"\s*(?:(\d+)\s+)?([A-Za-z0-9]{3})\s+(\S?)\s+(-?\d+)([A-Za-z]?)\s*",
                             line[10:])
        if match:
            model, name, chain, number, icode = match.groups()
            if model in (None, "1"):
                residues.append((chain, int(number), icode, name))
    return residues


def chain_gap_findings(polymer: list[PdbAtom], deposit: Deposit) -> list[Finding]:
    """Only deposited missing residues establish a gap; numbering alone does not."""
    residues = {a.residue: a for a in polymer}
    ordered = sorted(residues)
    findings = []
    for left, right in zip(ordered, ordered[1:], strict=False):
        if left[0] != right[0]:
            continue
        missing = [f"{chain}:{name}{number}{icode}"
                   for chain, number, icode, name in deposit.missing_residues
                   if chain == left[0] and left[1:] < (number, icode) < right[1:]]
        if not missing:
            continue
        before, after = (_residue_label(residues[key]) for key in (left, right))
        findings.append(Finding(
            id="STRUCTURE_CHAIN_GAP", message=f"chain gap between {before} and {after}: "
            + ", ".join(missing) + " recorded as missing",
            suggestion="set split_at_gaps to write chain ends at the gaps; no caps are added",
            details={"before": before, "after": after, "missing": missing}))
    return findings


def _residue_label(atom: PdbAtom) -> str:
    return f"{atom.chain}:{atom.resname}{atom.resseq}{atom.icode}"


def selected_ordinals(output: Path, target: MappedAtoms, atom: str | list[int]) -> list[int]:
    """Resolve a selected name or validate ordinals passed back by a later operation."""
    selected = parse_pdb_atoms(output.read_text())
    atoms = selected.value[0]
    matches = atom if isinstance(atom, list) else [
        i for i, a in enumerate(atoms, 1) if f"{_residue_label(a)}.{a.name}" == atom]
    if isinstance(atom, str) and not matches and len({a.residue for a in atoms}) == 1:
        # A separately selected copy is the only copy in its output file.
        matches = [i for i, a in enumerate(atoms, 1) if f"{a.resname}#1 {a.name}" == atom]
        if len(matches) != 1:
            return []
    if (selected.unread or not matches or any(not 1 <= i <= len(atoms) for i in matches)
            or any(b.end > len(atoms) for b in target.ranges or ())):
        return []
    return matches


def deposit_origins(source: Path, mapping: AtomMapping, rows: list[int]) -> list[dict]:
    """Read deposited labels only for rows traced to the original input."""
    raw, deposit = read_structure_atoms(source).value
    if deposit.source_atoms != mapping.source_atoms:
        return []
    by_row = {a.source_row: a for a in raw}
    origins = []
    for row in rows:
        a = by_row.get(row)
        if a is None:
            return []
        origins.append(dict(sha256=mapping.source.sha256, model=deposit.first_model, row=row,
                            label=f"{_residue_label(a)}.{a.name}", serial=a.serial,
                            altloc=a.altloc, site_label=a.site_label))
    return origins


def discarded_chain_findings(atoms: list[PdbAtom], kept: list[PdbAtom]) -> list[Finding]:
    """Name discarded hetero residues between retained polymer residues, once per residue."""
    retained = {(a.residue, a.resname) for a in kept}
    polymer = {a.residue: a for a in kept if a.record == "ATOM"}
    discarded: dict[tuple, list[PdbAtom]] = {}
    for atom in atoms:
        key = (atom.residue, atom.resname)
        if (atom.record == "HETATM" and key not in retained
                and atom.resname not in water_names() | METAL_RESNAMES):
            discarded.setdefault(key, []).append(atom)
    findings = []
    for group in discarded.values():
        atom = group[0]
        neighbours = sorted((a for a in polymer.values() if a.chain == atom.chain),
                            key=lambda a: (a.resseq, a.icode))
        before = [a for a in neighbours if a.residue[1:] < atom.residue[1:]]
        after = [a for a in neighbours if a.residue[1:] > atom.residue[1:]]
        if not before or not after:
            continue
        residue, left, right = map(_residue_label, (atom, before[-1], after[0]))
        findings.append(Finding(
            id="STRUCTURE_CHAIN_RESIDUE_DISCARDED",
            message=f"discarded {residue} between {left} and {right}; the chain loses "
                    "this residue and is broken there",
            details={"residue": residue, "before": left, "after": right,
                     "atoms": len(group)}))
    return findings


def partition(atoms: list[PdbAtom], chains: list[str], keep: list[str], taken: set[int]):
    """The deposit's atoms by what a selection does with them: (the polymer of the kept
    chains, the heteroatoms kept with it, each kept name's residue count, each discarded
    name's residue count, the chains whose polymer is discarded, the kept labels that name
    no one residue). ``taken`` holds the ``id`` of atoms already split out (the ligands).
    An entry of ``keep`` without a colon is a residue name, kept at every copy in the kept
    chains; one with a colon is one HETATM residue of a kept chain by its deposited label
    (``"A:HOH416"``, or ``"A:416"`` where one residue has that number). A label matching
    none, or more than one, is returned with the labels it could have meant: the ones it
    matches, else the chain's nearest by residue number."""
    from collections import Counter

    names = {k for k in keep if ":" not in k}
    labels: dict[tuple, str] = {}  # each HETATM residue a label could name
    for a in atoms:
        if a.record == "HETATM" and a.chain in chains and id(a) not in taken:
            labels.setdefault((a.residue, a.resname), _residue_label(a))
    by_label: dict[str, list[tuple]] = {}
    for key, label in labels.items():
        (chain, resseq, icode), _ = key
        for said in (label, f"{chain}:{resseq}{icode}"):
            by_label.setdefault(said, []).append(key)
    single: set[tuple] = set()
    unmatched: dict[str, list[str]] = {}
    for entry in (k for k in keep if ":" in k):
        found = by_label.get(entry, [])
        if len(found) == 1:
            single.add(found[0])
            continue
        number = re.search(r"-?\d+(?=[A-Za-z]?$)", entry)
        chain = entry.partition(":")[0]
        unmatched[entry] = [labels[k] for k in found] or [labels[k] for k in sorted(
            (k for k in labels if k[0][0] == chain),
            key=lambda k: abs(k[0][1] - int(number.group())) if number else 0)[:5]]
    polymer: list[PdbAtom] = []
    hetero: list[PdbAtom] = []
    kept: Counter[str] = Counter()
    discarded: Counter[str] = Counter()
    other_chains: set[str] = set()
    seen: set[tuple] = set()
    for a in atoms:
        if id(a) in taken:
            continue
        first = (a.residue, a.resname) not in seen
        seen.add((a.residue, a.resname))
        if a.record == "ATOM":
            if a.chain in chains:
                polymer.append(a)
            else:
                other_chains.add(a.chain)
        elif a.chain in chains and (a.resname in names or (a.residue, a.resname) in single):
            hetero.append(a)
            kept[a.resname] += first
        else:
            discarded[a.resname] += first
    return polymer, hetero, kept, discarded, other_chains, unmatched


def one_letter_chains(chains: list[str]) -> dict[str, str] | None:
    """A one-character id for each chain written to a PDB file: its own where it has one,
    else one no other chain takes; None when there are more chains than ids."""
    taken = {c for c in chains if len(c) == 1}
    free = iter(c for c in CHAIN_IDS if c not in taken)
    out = {}
    for c in dict.fromkeys(chains):
        out[c] = c if len(c) == 1 else next(free, None)
    return out if None not in out.values() else None


def beyond_pdb_format(atoms: list[PdbAtom]) -> list[str]:
    """What of these atoms a PDB file cannot hold as pdb2gmx reads it: more atoms than its
    serials count, a residue number or name wider than its columns."""
    out = []
    if len(atoms) > 99999:
        out.append(f"{len(atoms)} atoms (a PDB file numbers 99999)")
    numbers = sorted({a.resseq for a in atoms})
    if numbers and (numbers[0] < -999 or numbers[-1] > 9999):
        out.append(f"residue numbers {numbers[0]}..{numbers[-1]} (four columns)")
    long = sorted({a.resname for a in atoms if len(a.resname) > 4})
    if long:
        out.append(f"residue names {long} (four columns)")
    return out


_MUTATION = re.compile(r"^(?P<chain>[^:\s]+):(?P<old>[A-Za-z]{3,4})(?P<num>-?\d+)"
                       r"(?P<icode>[A-Za-z]?)->(?P<new>[A-Za-z0-9]{3,4})$")


def apply_mutations(polymer: list[PdbAtom], mutations: list[str], *,
                    end_after: set[tuple[str, int, str]] | None = None
                    ) -> tuple[list[PdbAtom], list[str], tuple[str, Finding] | None]:
    """The polymer with each residue identity change made: a protonation state of the
    residue's family is a rename (``A:HIS64->HIE``), any other residue a side chain PDBFixer
    builds from the new residue's template on the kept backbone (``A:LEU99->ALA``). Returns
    the polymer, each change as made, and (summary, finding) for a target the polymer does
    not hold. Raises ImportError when a side chain is to be built without PDBFixer."""
    from myrmidon.knowledge.chemistry import protonation_variant

    names = {a.residue: a.resname for a in polymer}
    renames: dict[tuple, str] = {}
    swaps: dict[tuple, tuple[str, str]] = {}
    for spec in mutations:
        m = _MUTATION.match(spec.strip())
        key = (m.group("chain"), int(m.group("num")), m.group("icode")) if m else None
        if m is None or names.get(key) != m.group("old").upper():
            held = f"; {key[0]}:{names[key]}{key[1]}{key[2]} is there" if key in names else ""
            return polymer, [], (f"no residue {spec}", selection_finding(
                "STRUCTURE_MUTATION_TARGET_NOT_FOUND",
                f"{spec!r} names no residue of the selected polymer by chain, name and "
                f"number (as CHAIN:OLD<number>->NEW){held}",
                "name the residue as the deposit does", ["mutations"]))
        new = m.group("new").upper()
        if protonation_variant(m.group("old"), new):
            renames[key] = new
        else:
            swaps[key] = (m.group("old").upper(), new)
    out = [a.model_copy(update={"resname": renames[a.residue]}) if a.residue in renames
           else a for a in polymer]
    made = [f"{k[0]}:{names[k]}{k[1]}{k[2]}->{v} (renamed)" for k, v in renames.items()]
    if swaps:
        out, unbuilt = _swap_side_chains(out, swaps, end_after=end_after)
        if unbuilt:
            listed = ", ".join(f"{k[0]}:{swaps[k][0]}{k[1]}{k[2]}->{swaps[k][1]}"
                               for k in unbuilt)
            return polymer, [], (f"PDBFixer built no {listed}", selection_finding(
                "STRUCTURE_MUTATION_UNBUILT",
                f"PDBFixer returned no residue for {listed}: no template for the new "
                "residue, or the residue is not one it mutates", "name a standard residue",
                ["mutations"]))
        made += [f"{k[0]}:{old}{k[1]}{k[2]}->{new} (side chain built by PDBFixer)"
                 for k, (old, new) in swaps.items()]
    return out, made, None


_PROTON_ON = re.compile(r"^(?P<chain>[^:\s]+):(?P<name>[A-Za-z]{3,4})(?P<num>-?\d+)"
                        r"(?P<icode>[A-Za-z]?):(?P<atom>[A-Za-z0-9']{1,4})$")


def place_protons(polymer: list[PdbAtom], proton_on: list[str]
                  ) -> tuple[list[PdbAtom], list[str], tuple[str, Finding] | None]:
    """The polymer with the proton of each neutral acid (``A:ASP25:OD1``) on the atom named:
    the force field's template protonates its own oxygen, so the two oxygens exchange names
    and the one named becomes the template's. Returns the polymer, each placement as made,
    and (summary, finding) for a residue the polymer does not hold in a form with a
    choice, or an atom that cannot carry the proton."""
    from myrmidon.knowledge.chemistry import proton_sites

    names = {a.residue: a.resname for a in polymer}
    swapped: dict[tuple, tuple[str, str]] = {}
    for spec in proton_on:
        m = _PROTON_ON.match(spec.strip())
        key = (m.group("chain"), int(m.group("num")), m.group("icode")) if m else None
        sites = proton_sites(names.get(key, ""))
        if m is None or not sites or m.group("atom").upper() not in sites:
            held = (f"; {names[key]} has {', '.join(proton_sites(names[key])) or 'one place'}"
                    " for it" if key in names else "")
            return polymer, [], (f"no proton site {spec}", selection_finding(
                "STRUCTURE_PROTON_SITE_INVALID",
                f"{spec!r} names no atom that carries the proton of a residue of the "
                f"selected polymer in a neutral acid form (as CHAIN:NAME<number>:ATOM){held}",
                "protonate the residue as ASH or GLH, naming one of its carboxylate oxygens",
                ["proton_on"]))
        if m.group("atom").upper() != sites[-1]:
            swapped[key] = (sites[0], sites[-1])
    out = [a.model_copy(update={"name": dict(zip(swapped[a.residue], swapped[a.residue][::-1],
                                                   strict=True)).get(a.name, a.name)})
           if a.residue in swapped else a for a in polymer]
    return out, [f"{k[0]}:{names[k]}{k[1]}{k[2]}: proton on {a} (names of {a} and {b} "
                 "exchanged)" for k, (a, b) in swapped.items()], None


def _swap_side_chains(polymer: list[PdbAtom], swaps: dict[tuple, tuple[str, str]], *,
                      end_after: set[tuple[str, int, str]] | None = None
                      ) -> tuple[list[PdbAtom], list[tuple]]:
    """PDBFixer's mutation of each residue named, its new side chain built and relaxed
    against the rest held fixed, every other residue as given; and the residues named that
    PDBFixer returned none for."""
    import io

    from openmm import unit
    from pdbfixer import PDBFixer

    fixer = PDBFixer(pdbfile=io.StringIO(
        pdb_records(polymer, [], {}, "REMARK", end_after=end_after)))
    by_chain: dict[str, list[str]] = {}
    for (chain, num, _), (old, new) in swaps.items():
        by_chain.setdefault(chain, []).append(f"{old}-{num}-{new}")
    for chain, specs in by_chain.items():
        fixer.applyMutations(specs, chain)
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    made: dict[tuple, list[PdbAtom]] = {}
    for res in fixer.topology.residues():
        key = (res.chain.id.strip(), int(res.id), res.insertionCode.strip())
        if key not in swaps:
            continue
        for atom in res.atoms():
            if atom.element is None or atom.element.symbol == "H":
                continue
            x, y, z = fixer.positions[atom.index].value_in_unit(unit.angstrom)
            made.setdefault(key, []).append(PdbAtom(
                record="ATOM", serial=0, name=atom.name, altloc="", resname=swaps[key][1],
                chain=key[0], resseq=key[1], icode=key[2],
                element=atom.element.symbol.upper(), x=x, y=y, z=z))
    unbuilt = [k for k in swaps if k not in made]
    out: list[PdbAtom] = []
    for a in polymer:
        if a.residue not in swaps:
            out.append(a)
        elif a.residue in made:
            out.extend(b.model_copy(update={"segment": a.segment}) for b in made.pop(a.residue))
    return out, unbuilt


def metal_shells(atoms: list[PdbAtom], cutoff: float = 3.0) -> list[str]:
    """Each metal's coordinating atoms within ``cutoff`` Å (inclusive), nearest first: what
    binds it, from the polymer, a ligand or a water (``"A:ZN201: A:HIS94 NE2 2.05"``).
    Distances only: a near atom is not named a coordination."""
    metals = [a for a in atoms if a.record == "HETATM"
              and (a.resname in METAL_RESNAMES or a.element in METAL_RESNAMES)]
    if not metals:
        return []
    partners = [a for a in atoms
                if a.element not in ("C", "H", "D") and a.resname not in METAL_RESNAMES]
    out = []
    for m, found in zip(metals, _within([a.xyz for a in partners], [m.xyz for m in metals],
                                        cutoff), strict=True):
        near = [(d, partners[k]) for d, k in found if partners[k] is not m]
        out.append(f"{m.chain}:{m.resname}{m.resseq}{m.icode}: " + (", ".join(
            f"{a.chain}:{a.resname}{a.resseq}{a.icode} {a.name} {d:.2f}" for d, a in near)
            or f"nothing within {cutoff:g} A"))
    return out


#: how many bridging waters a system's profile names; ``pocket_waters`` counts them all
BRIDGING_WATERS = 12
#: the names a histidine carries, as deposited or as a force field names its states
HISTIDINE_RESNAMES = frozenset({"HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"})
#: the names an aspartate or glutamate carries, likewise
CARBOXYLATE_RESNAMES = frozenset({"ASP", "GLU", "ASH", "GLH"})


def histidine_environments(polymer: list[PdbAtom], all_atoms: list[PdbAtom],
                           cutoff: float = POCKET_CUTOFF_A) -> list[str]:
    """Around each histidine's ring nitrogens, as deposited: the heavy atoms other than
    carbon of other residues (polymer, ligand, metal or water) within ``cutoff`` Å of ND1
    and of NE2, up to two each, nearest first
    (``"A:HIS57: ND1 -> A:ASP102 OD2 2.71; NE2 -> A:SER195 OG 3.03"``). A histidine with
    none is left out; the one with the shortest distance comes first. Distances only: no
    tautomer or protonation state is read from them."""
    rings = [a for a in polymer
             if a.resname in HISTIDINE_RESNAMES and a.name.strip() in ("ND1", "NE2")]
    around = [a for a in all_atoms if heteroatom(a)]
    said: dict[str, dict[str, str]] = {}
    shortest: dict[str, float] = {}
    for n, found in zip(rings, _within([a.xyz for a in around], [n.xyz for n in rings],
                                       cutoff), strict=True):
        near = [(d, around[k]) for d, k in found
                if (around[k].residue, around[k].resname) != (n.residue, n.resname)][:2]
        if not near:
            continue
        label = _residue_label(n)
        said.setdefault(label, {})[n.name.strip()] = ", ".join(
            f"{_residue_label(a)} {a.name.strip()} {d:.2f}" for d, a in near)
        shortest[label] = min(near[0][0], shortest.get(label, cutoff))
    return [f"{label}: " + "; ".join(f"{name} -> {said[label][name]}"
                                     for name in ("ND1", "NE2") if name in said[label])
            for label in sorted(said, key=shortest.__getitem__)]


def carboxylate_pairs(polymer: list[PdbAtom], cutoff: float = POCKET_CUTOFF_A) -> list[str]:
    """The aspartate and glutamate pairs whose carboxylate oxygens lie within ``cutoff`` Å
    of each other, as deposited: the closest oxygen pair of each residue pair, shortest
    first (``"A:GLU35 OE2 - A:ASP52 OD1 (2.88 A)"``). Distances only: no protonation state
    is read from them."""
    oxygens = [a for a in polymer if a.resname in CARBOXYLATE_RESNAMES
               and a.name.strip() in ("OD1", "OD2", "OE1", "OE2")]
    closest: dict[tuple, tuple[float, PdbAtom, PdbAtom]] = {}
    xyz = [a.xyz for a in oxygens]
    for i, found in enumerate(_within(xyz, xyz, cutoff)):
        for d, k in found:
            a, b = oxygens[i], oxygens[k]
            if k > i and a.residue != b.residue:
                pair = tuple(sorted((a.residue, b.residue)))
                if pair not in closest or d < closest[pair][0]:
                    closest[pair] = (d, a, b)
    return [f"{_residue_label(a)} {a.name.strip()} - {_residue_label(b)} {b.name.strip()} "
            f"({d:.2f} A)" for d, a, b in sorted(closest.values(), key=lambda c: c[0])]


def bridging_waters(polymer: list[PdbAtom], anchors: list[PdbAtom], waters: list[PdbAtom],
                    cutoff: float = POCKET_CUTOFF_A) -> list[str]:
    """The crystal waters whose oxygen lies within ``cutoff`` Å of both a heavy atom other
    than carbon of ``anchors`` (ligand copies and metals) and one of the polymer, as
    deposited: each with its nearest atom of either
    (``"A:HOH416: A:BEN246 N2 2.91, A:VAL227 O 2.78"``), the shortest sum of the two
    distances first. Its label is what a selection's ``keep`` takes. Distances only: no
    interaction is named."""
    oxygens = [w for w in waters if heteroatom(w)]
    sides = [[a for a in side if heteroatom(a)] for side in (anchors, polymer)]
    near = [_within([a.xyz for a in side], [w.xyz for w in oxygens], cutoff) for side in sides]
    found = sorted(
        (by_anchor[0][0] + by_polymer[0][0], i, by_anchor[0], by_polymer[0])
        for i, (by_anchor, by_polymer) in enumerate(zip(*near, strict=True))
        if by_anchor and by_polymer)
    return [f"{_residue_label(oxygens[i])}: " + ", ".join(
        f"{_residue_label(side[k])} {side[k].name.strip()} {d:.2f}"
        for side, (d, k) in zip(sides, hit, strict=True)) for _, i, *hit in found]


def atom_count(path) -> Reading[int | None]:
    """How many atoms a structure file holds: a .gro's count line, a PDB's ATOM and HETATM
    records of the first model; None for a file it cannot read so."""
    from pathlib import Path

    path = Path(path)
    if path.suffix.lower() == ".gro":
        reading = Reading(None)
        read = gro.header(path)
        if isinstance(read, gro.GroUnread):
            reading.skip("GRO atom count", read.row, read.reason, file=str(path))
        else:
            reading.value = read.declared_atoms
        return reading
    try:
        text = path.read_text(errors="replace")
    except OSError as exc:
        reading = Reading(None)
        reading.skip("structure", str(path), str(exc), file=str(path))
        return reading
    if path.suffix.lower() in (".pdb", ".ent"):
        read = parse_pdb_atoms(text)
        return Reading(len(read.value[0]) if not read.unread else None, read.unread)
    reading = Reading(None)
    reading.skip("structure", str(path), "unsupported atom-count format", file=str(path))
    return reading


METAL_RESNAMES = frozenset({
    "ZN", "MG", "FE", "FE2", "CA", "MN", "CU", "CU1", "CO", "NI", "NA", "K", "CD", "HG",
})


class SystemProfile(BaseModel):
    """The physical facts of a system's files, read deterministically for the agent to reason
    over: its chains and residues, sequence gaps, disulfide candidates with their S-S
    distances, histidines and what lies around their ring nitrogens, close carboxylate
    pairs, coordinated metals, the crystal waters between a ligand or metal and the
    polymer, the ligand's atoms and hydrogens, and where the topology's residue numbering
    departs from the deposited one."""

    chains: list[str] = Field(default_factory=list)
    protein_residues: int = 0
    protein_atoms: int = 0
    ligand: str | None = None
    ligand_atoms: int = 0
    ligand_hydrogens: int | None = None
    ligands: list[str] = Field(default_factory=list)  # "A:LIG167 (10 atoms, 0 hydrogens)"
    sequence_gaps: list[str] = Field(default_factory=list)  # e.g. "A:2-21"
    disulfide_candidates: list[str] = Field(default_factory=list)  # e.g. "A:CYS14-A:CYS38 (2.04 A)"
    histidines: list[str] = Field(default_factory=list)  # e.g. "A:HIS31"
    # deposited distances, nearest first: "A:HIS57: ND1 -> A:ASP102 OD2 2.71; NE2 -> ..."
    histidine_contacts: list[str] = Field(default_factory=list)
    # e.g. "A:GLU35 OE2 - A:ASP52 OD1 (2.88 A)"
    carboxylate_pairs: list[str] = Field(default_factory=list)
    contacts_note: str | None = None  # CONTACTS_ARE_NOT_STATES, beside any distance above
    metals: list[str] = Field(default_factory=list)  # e.g. "A:ZN201"
    # crystal waters within 3.5 A of both a ligand or metal and the polymer (atoms other
    # than carbon): how many, and the nearest of them with the atom each lies nearest
    pocket_waters: int = 0
    bridging_waters: list[str] = Field(default_factory=list)  # "A:HOH416: A:BEN246 N2 2.91, ..."
    forcefield: str | None = None
    restraint_defines: list[str] = Field(default_factory=list)
    tc_grps: str | None = None
    has_velocities: bool | None = None
    # topology 1-based resid -> deposited label "A:MET1", saved when numbering shifts
    residue_offset_examples: list[str] = Field(default_factory=list)
    has_residue_offset: bool = False
    # what the deposit states of its crystal, and each metal's coordinating atoms
    experimental_ph: float | None = None
    resolution_a: float | None = None
    metal_shells: list[str] = Field(default_factory=list)  # "A:ZN201: A:HIS94 NE2 2.05, ..."
    # residue identities the selection changed: "A:LEU99->ALA (side chain built by PDBFixer)"
    mutated_residues: list[str] = Field(default_factory=list)
    # what pdb2gmx decided by its own heuristics: "HIS15: HISD", "CYS6-CYS127", "LYS1: start"
    tautomers: list[str] = Field(default_factory=list)
    disulfides: list[str] = Field(default_factory=list)
    termini: list[str] = Field(default_factory=list)




def _within(points: list, queries: list, cutoff: float) -> list[list[tuple[float, int]]]:
    """For each query point, the points within ``cutoff`` (inclusive) of it, as
    (distance, index) nearest first, ties in the points' order. scipy's cKDTree finds them;
    the coordinates are a deposited structure's, with no periodic box. A point equal to its
    query is returned like any other: a caller drops the atom itself."""
    import numpy as np
    from scipy.spatial import cKDTree

    if not points or not queries:
        return [[] for _ in queries]
    xyz, at = np.asarray(points, dtype=float), np.asarray(queries, dtype=float)
    found = cKDTree(xyz).query_ball_point(at, cutoff)
    return [sorted((float(np.linalg.norm(xyz[k] - q)), k) for k in near)
            for q, near in zip(at, found, strict=True)]


def build_residue_map(polymer_atoms: list) -> dict[int, str]:
    """Map 1-based topology resid to deposited PDB 'chain:resname+resseq+icode'."""
    mapping: dict[int, str] = {}
    seen: list[tuple[tuple[str, int, str], str]] = []
    seen_set: set[tuple[str, int, str]] = set()
    for a in polymer_atoms:
        key = a.residue
        if key not in seen_set:
            seen_set.add(key)
            seen.append((key, a.resname))
    for top_resid, ((chain, resseq, icode), resname) in enumerate(seen, start=1):
        mapping[top_resid] = f"{chain}:{resname}{resseq}{icode}"
    return mapping


def inspect_pdb_atoms(
    atoms: list,
    *,
    selected_chains: list[str] | None = None,
    ligand_name: str | None = None,
    ligand_atoms: list | None = None,
    ligand_hydrogens: int | None = None,
    ligands: list[str] | None = None,
    deposit: Deposit | None = None,
    mutated: list[str] | None = None,
) -> tuple[SystemProfile, dict[int, str]]:
    """Inspect parsed PdbAtom records to build a SystemProfile and a 1-based topology
    residue numbering map; with the deposit's header facts and the residues changed, when
    given."""
    chains = selected_chains or sorted({a.chain for a in atoms if a.record == "ATOM"})
    polymer = [a for a in atoms if a.record == "ATOM" and a.chain in chains]
    res_map = build_residue_map(polymer)

    # Sequence gaps & offset detection within each chain
    by_chain: dict[str, list[tuple[int, str, str]]] = {}
    seen_res: set[tuple[str, int, str]] = set()
    histidines: list[str] = []
    sg_atoms: list[tuple[str, tuple[float, float, float]]] = []
    for a in polymer:
        if a.residue not in seen_res:
            seen_res.add(a.residue)
            by_chain.setdefault(a.chain, []).append((a.resseq, a.icode, a.resname))
            if a.resname in HISTIDINE_RESNAMES:
                histidines.append(f"{a.chain}:{a.resname}{a.resseq}{a.icode}")
        if a.resname in ("CYS", "CYX") and a.name == "SG":
            sg_atoms.append((f"{a.chain}:{a.resname}{a.resseq}{a.icode}", a.xyz))

    gaps: list[str] = []
    for chain, residues in by_chain.items():
        for (r1, _, _), (r2, _, _) in zip(residues, residues[1:], strict=False):
            if r2 > r1 + 1:
                gaps.append(f"{chain}:{r1}-{r2}")

    # Disulfide candidates (SG-SG < 2.5 A)
    disulfides: list[str] = []
    near_sg = _within([c for _, c in sg_atoms], [c for _, c in sg_atoms], 2.5)
    for i, found in enumerate(near_sg):
        for d, k in sorted(found, key=lambda pair: pair[1]):
            if k > i:
                disulfides.append(f"{sg_atoms[i][0]}-{sg_atoms[k][0]} ({d:.2f} A)")

    # Metals & pocket waters
    metals: list[str] = []
    metal_atoms: list[PdbAtom] = []
    waters: list[PdbAtom] = []
    for a in atoms:
        if a.record == "HETATM":
            if a.resname in METAL_RESNAMES or a.element in METAL_RESNAMES:
                metal_atoms.append(a)
                if _residue_label(a) not in metals:
                    metals.append(_residue_label(a))
            elif a.resname in water_names():
                waters.append(a)

    lig_list = ligand_atoms or (
        [a for a in atoms if a.record == "HETATM" and a.resname == ligand_name]
        if ligand_name else []
    )
    bridging = bridging_waters(polymer, [*lig_list, *metal_atoms], waters)

    offsets: list[str] = []
    for top_id, label in res_map.items():
        # label is e.g. "A:THR21"
        num_str = "".join(ch for ch in label.split(":", 1)[-1][3:] if ch.isdigit() or ch == "-")
        if num_str and int(num_str) != top_id:
            offsets.append(f"topol resid {top_id} -> PDB {label}")

    his_contacts = histidine_environments(polymer, atoms)
    acid_pairs = carboxylate_pairs(polymer)
    profile = SystemProfile(
        chains=chains,
        protein_residues=len(res_map),
        protein_atoms=len(polymer),
        ligand=ligand_name,
        ligand_atoms=len(lig_list),
        ligand_hydrogens=ligand_hydrogens,
        ligands=ligands or [],
        sequence_gaps=gaps,
        disulfide_candidates=disulfides,
        histidines=histidines[:20],
        histidine_contacts=his_contacts[:20],
        carboxylate_pairs=acid_pairs,
        contacts_note=(CONTACTS_ARE_NOT_STATES if his_contacts or acid_pairs or bridging
                       else None),
        metals=metals,
        metal_shells=metal_shells(atoms),
        pocket_waters=len(bridging),
        bridging_waters=bridging[:BRIDGING_WATERS],
        residue_offset_examples=offsets[:10],
        has_residue_offset=bool(offsets),
        experimental_ph=deposit.experimental_ph if deposit else None,
        resolution_a=deposit.resolution_a if deposit else None,
        mutated_residues=mutated or [],
    )
    return profile, res_map


RESIDUE_MAP_FILE = ".myrmidon/residue_map.json"


def _beside(path: Path) -> Path:
    return path.with_name(path.name + ".myrmidon.json")


def save_residue_map(workspace_root: Path, res_map: dict[int, str],
                     beside: Path | None = None) -> None:
    """The deposited label of each residue of a selected macromolecule: beside its file
    (``beside``), so each system built from it keeps its own, and as the study's last."""
    if not res_map:
        return
    labels = {str(k): v for k, v in res_map.items()}
    target = workspace_root / RESIDUE_MAP_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(labels, indent=1) + "\n")
    if beside is not None:
        _beside(beside).write_text(json.dumps(
            {"written_by": "structure_select", "residue_map": labels}, indent=1) + "\n")


def residue_map_file(workspace_root: Path | None, beside: Path | None = None) -> Path | None:
    """The residue map that labels a system: the one beside its file (``beside``), which a
    selection wrote or a build carried, else the study's last; None when neither is."""
    if beside is not None and _beside(beside).is_file():
        try:
            held = json.loads(_beside(beside).read_text())
        except (OSError, ValueError):  # No data lost: another writer's sidecar holds no map
            held = None
        if isinstance(held, dict) and "residue_map" in held:
            return _beside(beside)
    if workspace_root is not None and (workspace_root / RESIDUE_MAP_FILE).is_file():
        return workspace_root / RESIDUE_MAP_FILE
    return None


def carry_residue_map(sources: list[Path | None], targets: list[Path]) -> None:
    """The residue map beside the first of ``sources`` that has one of its own, written
    beside each of ``targets``, and none beside them when no source has one: a system built
    from a selection keeps that selection's labels, and a rebuild never keeps another's."""
    found = next((f for s in filter(None, sources)
                  if (f := residue_map_file(None, s)) is not None), None)
    for target in targets:
        if found is not None:
            _beside(target).write_text(found.read_text())
        elif residue_map_file(None, target) is not None:
            _beside(target).unlink()


def load_residue_map(workspace_root: Path | None,
                     beside: Path | None = None) -> Reading[dict[int, str]]:
    """Read deposited residue labels (``residue_map_file``) and preserve corrupt metadata
    separately from absence."""
    reading = Reading({})
    target = residue_map_file(workspace_root, beside)
    if target is None:
        return reading
    raw = ""
    try:
        raw = target.read_text()
        data = json.loads(raw)
        if isinstance(data, dict) and target.name.endswith(".myrmidon.json"):
            data = data.get("residue_map")
        if not isinstance(data, dict):
            raise ValueError("residue map must be an object")
    except (OSError, ValueError) as exc:
        reading.skip("residue map", raw, str(exc), file=str(target))
        return reading
    for key, label in data.items():
        try:
            index = int(key)
            if index <= 0 or str(index) != key:
                raise ValueError("expected a positive canonical residue index")
            if not isinstance(label, str) or not label.strip():
                raise ValueError("expected a nonempty deposited residue label")
        except ValueError as exc:
            reading.skip("residue map", f"{key}: {label!r}", str(exc), file=str(target))
            continue
        reading.value[index] = label
    return reading


# --- the steps that fetch a deposit and select what it contributes ---------------------


_NO_GEMMI = "reading mmCIF needs gemmi (pip install 'myrmidon[structure]')"


class FetchPdbRequest(BaseModel):
    """A deposited structure, or a chemical component's reference coordinates, fetched."""

    pdb_id: str | None = Field(default=None, description="4-character RCSB PDB id, e.g. 1ABC")
    component: str | None = Field(default=None, pattern=r"^[A-Za-z0-9]{1,5}$",
        description="chemical component code; writes the dictionary's ideal reference "
        "coordinates with bonds and a ligand sidecar. Give component or pdb_id")

    @model_validator(mode="after")
    def _one_source(self) -> FetchPdbRequest:
        if (self.pdb_id is None) == (self.component is None):
            raise ValueError("give exactly one of pdb_id or component")
        return self


@recorded("fetch_pdb", external=True,
          contract=Contract(produces=(Produces("structure", layout_of=new_atoms),)))
def fetch_pdb(ctx: ToolContext, params: FetchPdbRequest) -> Observation:
    """A PDB entry as mmCIF with its chains and experimental conditions, or a component's
    ideal coordinates with bonds and a ligand sidecar, written into the study."""
    if params.component is not None:
        code = params.component.upper()
        entry = ccd_facts(code)
        if not entry:
            return failed("CCD_COMPONENT_UNAVAILABLE", f"could not read component {code}",
                          "check the component code and dictionary availability")
        stage = ctx.workspace.stage("fetch")
        try:
            lig = write_component(stage, code, entry)
        except ValueError as exc:
            # No data lost: the call is refused or failed, naming why; nothing is read in part
            return refused([selection_finding("STRUCTURE_EXCEEDS_PDB_FORMAT", str(exc),
                                               "supply a supported structure file", ["component"])])
        if lig is None:
            return refused([selection_finding(
                "COMPONENT_COORDINATES_ABSENT",
                f"no complete ideal coordinate table was available for component {code}",
                "supply the component's structure file", ["component"])])
        artifact = ArtifactRef.from_path(stage / lig["file"], "structure", root=ctx.workspace.root)
        findings = _ligand_findings([lig])
        return Observation(
            ok=True, summary=f"Fetched component {code}: {lig['atoms']} atoms at dictionary "
            "ideal coordinates, with bonds and ligand sidecar; the reference form is not "
            "a protonation assignment at the study's pH",
            source=f"ccd:{code}:ideal", artifacts=[artifact],
            ligands=[lig],
            n_atoms=lig["atoms"], findings=findings,
            result=StructurePreparation(phase="fetched", chains=["A"], n_atoms=lig["atoms"],
                ligands=[SelectedLigand(label=lig["label"], path=artifact.path,
                                        sha256=artifact.sha256)]))
    pdb_id = params.pdb_id.strip().lower()
    if len(pdb_id) != 4 or not pdb_id.isalnum():
        return failed("PDB_ID_INVALID", f"'{params.pdb_id}' is not a valid 4-character PDB id",
                      "set pdb_id to the entry's 4-character id, found with lookup source=pdb",
                      source=f"rcsb:{params.pdb_id}")
    try:
        resp = httpx.get(f"https://files.rcsb.org/download/{pdb_id}.cif", timeout=60,
                         follow_redirects=True)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        # No data lost: the call is refused or failed, naming why; nothing is read in part
        if exc.response.status_code == 404:
            return failed("PDB_ENTRY_NOT_FOUND", f"RCSB holds no entry {pdb_id.upper()}",
                          "set pdb_id to an entry found with lookup source=pdb",
                          source=f"rcsb:{pdb_id}")
        return failed("RCSB_REQUEST_FAILED", f"RCSB fetch failed for {pdb_id}: {exc}",
                      source=f"rcsb:{pdb_id}")
    except httpx.HTTPError as exc:
        # No data lost: the call is refused or failed, naming why; nothing is read in part
        return failed("RCSB_REQUEST_FAILED", f"RCSB fetch failed for {pdb_id}: {exc}",
                      source=f"rcsb:{pdb_id}")
    path = ctx.workspace.stage("fetch") / f"{pdb_id}.cif"
    path.write_bytes(resp.content)
    fetched = [ArtifactRef.from_path(path, "structure", root=ctx.workspace.root)]
    try:
        reading = read_structure_atoms(path)
        atoms, deposit = reading.value
    except ImportError:
        # No data lost: the call is refused or failed, naming why; nothing is read in part
        return refused([selection_finding("STRUCTURE_READER_MISSING", _NO_GEMMI,
                                          "install it", [])],
                       summary=f"Fetched {pdb_id.upper()}, which {_NO_GEMMI}",
                       source=f"rcsb:{pdb_id}", artifacts=fetched)
    profile, _ = inspect_pdb_atoms(atoms, deposit=deposit)
    chains = sorted({a.chain for a in atoms})
    hets = sorted({a.resname for a in atoms if a.record == "HETATM"} - water_names())
    return Observation(
        ok=True,
        summary=f"Fetched {pdb_id.upper()}: {len(atoms)} atoms, chains {chains}, non-water "
        f"heteroatoms {hets or 'none'}"
        + (f", {deposit.resolution_a:g} A" if deposit.resolution_a else "")
        + (f", crystallised at pH {deposit.experimental_ph:g}"
           if deposit.experimental_ph is not None else ""),
        source=f"rcsb:{pdb_id}", artifacts=fetched, n_atoms=len(atoms), chains=chains,
        result=StructurePreparation(phase="fetched", chains=chains, n_atoms=len(atoms)),
        findings=reading.findings(str(path)),
        het_residues=hets, system_profile=profile.model_dump(exclude_defaults=True))




def _listed(atoms: dict[str, list[str]]) -> str:
    return "; ".join(f"{r} {' '.join(n)}" for r, n in atoms.items())


class StructureSelectRequest(BaseModel):
    """What a deposited structure contributes to a system: chains, ligand copies, kept
    heteroatoms, residue states."""

    structure: str = Field(description="deposited structure (.cif or .pdb), workspace-relative")
    chains: list[str] = Field(
        min_length=1, description="chain ids whose polymer (ATOM records) is kept as the "
        "macromolecule, as the deposit names them, e.g. ['A']")
    ligand: str | None = Field(
        default=None, description="residue name of one ligand copy to split out (e.g. "
        "'LIG'); null with no ligands is an apo system")
    ligand_chain: str | None = Field(
        default=None, description="that copy's chain, when the residue name occurs in more "
        "than one chain")
    ligand_resid: int | None = Field(
        default=None, description="that copy's residue number, when the residue name occurs "
        "more than once")
    ligands: list[str] = Field(
        default_factory=list, description="residue names split out at every copy in the kept "
        "chains (a cofactor and a substrate; one cofactor per chain of a dimer), each copy "
        "its own file")
    keep: list[str] = Field(
        default_factory=list,
        description="heteroatoms kept with the macromolecule: a residue name keeps every "
        "copy in the kept chains (a structural metal as 'ZN', all crystal waters as 'HOH'), "
        "a deposited residue label keeps that one residue ('A:HOH416', as bridging_waters "
        "names a water); each name is written after TER as a chain of its own so pdb2gmx "
        "types it apart from the polymer; every other HETATM residue is discarded and "
        "counted, and a label the kept chains do not hold is refused")
    mutations: list[str] = Field(
        default_factory=list,
        description="residue identity changes, as CHAIN:OLD<number>->NEW: a protonation "
        "state is a rename ('A:HIS64->HIE', 'A:ASP25->ASH'), which pdb2gmx then keeps; any "
        "other residue a side chain built by PDBFixer ('A:LEU99->ALA'). The states are the "
        "researcher's")
    proton_on: list[str] = Field(
        default_factory=list,
        description="the heavy atom that carries the proton of a neutral acid, as "
        "CHAIN:NAME<number>:ATOM ('A:ASP25:OD1'; the residue is renamed 'A:ASP25->ASH' in "
        "mutations): the force field places it on one oxygen of its own, and the two oxygens "
        "exchange names so the one named carries it, the deposited coordinates kept",
    )
    build_missing_atoms: bool = Field(
        default=True,
        description="build the heavy atoms residues of the kept chains lack (a side chain "
        "the deposit leaves out as disordered; pdb2gmx refuses a residue without them) from "
        "the residue's template with PDBFixer, each one listed; false keeps the residues "
        "as deposited. Missing residues are never built")
    altloc: str = Field(
        default="A", min_length=1, max_length=1,
        description="the alternate location kept where atoms have more than one")
    split_at_gaps: bool = Field(
        default=False, description="write a chain end at each gap supported by deposited "
        "missing-residue records; no missing residues or terminal caps are added")
    protein_output: str = Field(default="protein.pdb", description="bare file name")

    @model_validator(mode="after")
    def _named_once(self) -> StructureSelectRequest:
        if self.ligand is not None and self.ligand in self.ligands:
            raise ValueError(f"{self.ligand} is named in ligand and in ligands; name it once")
        return self


def _relabel(label: str, chains: dict[str, str]) -> str:
    """``"X:REST"`` with its chain X as ``chains`` maps it."""
    chain, sep, rest = label.partition(":")
    return f"{chains.get(chain, chain)}{sep}{rest}"


@recorded("structure_select", contract=Contract(
    consumes={"structure": "structure"},
    produces=(Produces("structure", layout_of=lambda _: ("mapped", "atom_mapping")),
              Produces("atom_mapping"))))
def select_structure(ctx: ToolContext, params: StructureSelectRequest) -> Observation:
    """The macromolecule a deposit holds (the chains kept, residues mutated or renamed as
    named, missing heavy atoms built), one file per ligand copy, and what is discarded, with
    the counts and the dictionary's facts."""
    source = resolve_in_ws(ctx, params.structure)
    source_ref = next((a for a in CALL_INPUTS.get() if a.role == "structure"), None)
    extra_inputs = []
    # The parameter walk keeps a symlink's spelling. Bind the map to the
    # actual file so a second name cannot hide its recorded producer.
    if source_ref is None or source_ref.path != ctx.workspace.relpath(source.resolve()):
        source_ref = ArtifactRef.from_path(source, "structure", root=ctx.workspace.root)
        extra_inputs.append(source_ref)

    read_findings: list[Finding] = []

    def refuse(summary: str, finding: Finding) -> Observation:
        return refused([finding, *read_findings], summary=summary)

    try:
        reading = read_structure_atoms(source)
        raw, deposit = reading.value
        read_findings = reading.findings(str(source))
    except ImportError:
        # No data lost: the call is refused or failed, naming why; nothing is read in part
        return refuse(f"{params.structure} is mmCIF", selection_finding(
            "STRUCTURE_READER_MISSING", _NO_GEMMI, "install it, or give the entry as .pdb", []))
    if any(u.section in ("ATOM", "HETATM") for u in reading.unread):
        return refused(read_findings, summary="structure atom records could not all be read")
    atoms, n_alt, lacking = resolve_altlocs(raw, params.altloc)
    if lacking:
        return refuse(
            f"{len(lacking)} residue(s) have alternate locations without {params.altloc!r}",
            selection_finding("STRUCTURE_ALTLOC_MISSING",
                              f"residues {', '.join(lacking[:10])} have alternate locations, "
                              f"none of them {params.altloc!r}",
                              "name the location they have in altloc", ["altloc"]))
    present = sorted({a.chain for a in atoms if a.record == "ATOM"})
    missing = [c for c in params.chains if c not in present]
    if missing:
        return refuse(
            f"no polymer chain {', '.join(missing)} in {params.structure}",
            selection_finding("STRUCTURE_CHAIN_NOT_FOUND",
                              f"chains {missing} carry no ATOM records; the file's chains are "
                              f"{present}", "name chains the file has", ["chains"]))
    instances, refusal = ligand_instances(
        atoms, params.chains, params.ligands,
        (params.ligand, params.ligand_chain, params.ligand_resid) if params.ligand else None)
    if refusal is not None:
        return refuse(*refusal)
    ligand_atoms = [a for inst in instances for a in inst]
    polymer, hetero, kept, discarded, other_chains, unmatched = partition(
        atoms, params.chains, params.keep, {id(a) for a in ligand_atoms})
    if unmatched:
        return refuse(
            f"keep names {len(unmatched)} residue label(s) that match no one HETATM residue "
            "of the kept chains",
            selection_finding(
                "STRUCTURE_KEEP_NOT_FOUND",
                "; ".join(f"{entry} matches no one residue"
                          + (f" (the kept chains hold {', '.join(near)})" if near else "")
                          for entry, near in unmatched.items()),
                "name a HETATM residue of a kept chain by its deposited label, or a residue "
                "name to keep every copy", ["keep"]))
    kept_residues = {a.residue for a in polymer + hetero + ligand_atoms}
    omitted = spans({a.source_row for a in raw if a.source_row is not None} -
                    {a.source_row for a in polymer + hetero + ligand_atoms})
    gaps = chain_gap_findings(polymer, deposit)
    advisory = [*discarded_chain_findings(atoms, polymer + hetero + ligand_atoms),
                *ligand_bond_findings(polymer, ligand_atoms, deposit), *gaps]

    # the selected subset as the PDB format holds it: one-character chains, its own serials
    chain_ids = one_letter_chains([a.chain for a in polymer + hetero + ligand_atoms])
    beyond = beyond_pdb_format(polymer + hetero)
    if chain_ids is None or beyond:
        return refuse("the selection does not fit a PDB file", selection_finding(
            "STRUCTURE_EXCEEDS_PDB_FORMAT",
            "the selected atoms hold " + "; ".join(
                beyond or ["more chains than a PDB file has one-character ids"]),
            "select fewer chains; pdb2gmx reads no larger file", ["chains"]))
    deposited = {v: k for k, v in chain_ids.items()}
    gap_labels = {f.details["before"] for f in gaps} if params.split_at_gaps else set()
    end_after = {(chain_ids[a.chain], a.resseq, a.icode) for a in polymer
                 if f"{a.chain}:{a.resname}{a.resseq}{a.icode}" in gap_labels}
    polymer = [a.model_copy(update={"chain": chain_ids[a.chain]}) for a in polymer]
    try:
        polymer, mutated, refusal = apply_mutations(
            polymer, [_relabel(m, chain_ids) for m in params.mutations], end_after=end_after)
    except ImportError:
        # No data lost: the call is refused or failed, naming why; nothing is read in part
        return refuse("PDBFixer is not installed", selection_finding(
            "STRUCTURE_PDBFIXER_MISSING", "building a mutated side chain needs PDBFixer "
            "(pip install 'myrmidon[structure]')", "install it", ["mutations"]))
    if refusal is not None:
        return refuse(*refusal)
    polymer, placed, refusal = place_protons(
        polymer, [_relabel(m, chain_ids) for m in params.proton_on])
    if refusal is not None:
        return refuse(*refusal)
    mutated = [_relabel(m, deposited) for m in mutated + placed]
    if any("PDBFixer" in m for m in mutated):
        advisory.append(Finding(
            id="STRUCTURE_RESIDUES_MUTATED",
            message="side chains built for " + ", ".join(m for m in mutated if "PDBFixer" in m)
            + ": their positions are modelled, not observed"))

    built: dict[str, list[str]] = {}
    unbuilt = "build_missing_atoms is false"
    if params.build_missing_atoms:
        try:
            polymer, built = build_missing_atoms(polymer, end_after=end_after)
            built = {_relabel(k, deposited): v for k, v in built.items()}
            unbuilt = "PDBFixer did not build them (no template, or not in the kept polymer)"
        except ImportError:
            # No data lost: the residues stay as deposited and the call says why
            unbuilt = "PDBFixer is not installed (pip install 'myrmidon[structure]')"
        except Exception as exc:  # noqa: BLE001 - the residues stay as deposited, said
            # No data lost: the residues stay as deposited and the call says why
            unbuilt = f"PDBFixer could not build them: {exc}"
    lacking_atoms = {r: n for r, n in deposit.missing.items()
                     if r.split(":", 1)[0] in params.chains and r not in built}
    if built:
        advisory.append(Finding(
            id="STRUCTURE_ATOMS_BUILT",
            message=f"built the heavy atoms {len(built)} residue(s) lacked "
            f"({_listed(built)}) from their templates with PDBFixer: their positions are "
            "modelled, not observed",
            suggestion="build_missing_atoms false keeps the residues as deposited"))
    if lacking_atoms:
        advisory.append(Finding(
            id="STRUCTURE_ATOMS_MISSING",
            message=f"{len(lacking_atoms)} residue(s) lack heavy atoms in the deposit "
            f"({_listed(lacking_atoms)}) and were not built: {unbuilt}",
            means="pdb2gmx refuses a residue without its heavy atoms"))
    # what is kept beside the macromolecule is written as chains of its own, after TER:
    # pdb2gmx types a chain by its residues and refuses one that mixes them
    kept_chains = hetero_chain_ids(list(kept), {a.chain for a in atoms if len(a.chain) == 1}
                                   | set(chain_ids.values()))
    stage = ctx.workspace.stage("select")
    protein_path = stage_output(stage, params.protein_output)
    rows: list[int | None] = []
    protein_path.write_text(pdb_records(
        polymer, hetero, kept_chains,
        f"REMARK   myrmidon structure_select from {source.name}: chains "
        f"{' '.join(params.chains)}, altloc {params.altloc}"
        + "".join(f"\nREMARK   chain {k} written as {v}" for k, v in chain_ids.items()
                  if k != v)
        + (f"\nREMARK   built by PDBFixer: {_listed(built)}" if built else "")
        + "".join(f"\nREMARK   mutated: {m}" for m in mutated), end_after=end_after,
        source_rows=rows))
    artifacts = [ArtifactRef.from_path(protein_path, "structure", root=ctx.workspace.root)]
    # one file per copy, each with its dictionary facts beside it: advisory, so an offline
    # selection still succeeds, and checked against the copy's own heavy atoms
    facts = {} if ctx.blinded else {
        name: ccd_facts(name) for name in dict.fromkeys(i[0].resname for i in instances)}
    ligands = write_instances(stage, instances, deposit.conect, facts, source.name, chain_ids,
                              deposit_atoms=atoms, kept=kept_residues)
    artifacts += [ArtifactRef.from_path(stage / lig["file"], "structure",
                                        root=ctx.workspace.root) for lig in ligands]
    protein = MappedAtoms.selected(artifacts[0], rows)
    protein.added = [i for i, a in enumerate(polymer, 1) if a.created]
    mapping = AtomMapping(
        study=ctx.workspace.root.name, producer=CALL_EVENT.get(),
        source=source_ref, source_event=ctx.workspace.ledger.producer(source_ref),
        supplied=ctx.workspace.supplied_input(source_ref.path),
        source_atoms=deposit.source_atoms, omitted=omitted,
        targets=[protein, *(
            MappedAtoms.selected(ref, [a.source_row for a in inst])
            for ref, inst in zip(artifacts[1:], instances, strict=True))])
    map_ref = mapping.write(stage, ctx.workspace.root)
    advisory += _ligand_findings(ligands)
    if deposit.models > 1:
        advisory.append(Finding(
            id="STRUCTURE_FIRST_MODEL",
            message=f"{params.structure} holds {deposit.models} models; the first is selected"))
    if n_alt:
        advisory.append(Finding(
            id="STRUCTURE_ALTLOC_CHOSEN",
            message=f"{n_alt} atoms have alternate locations; location {params.altloc!r} "
            "is kept for each", suggestion="name another in altloc to keep it instead"))
    one = ligands[0] if len(ligands) == 1 else None
    profile, res_map = inspect_pdb_atoms(
        atoms, selected_chains=params.chains,
        ligand_name=one["resname"] if one else None, ligand_atoms=ligand_atoms,
        ligand_hydrogens=one["hydrogens"] if one else None,
        ligands=[f"{lig['label']} ({lig['atoms']} atoms, {lig['hydrogens']} hydrogens)"
                 for lig in ligands], deposit=deposit, mutated=mutated)
    save_residue_map(ctx.workspace.root, res_map, beside=protein_path)
    n_residues = len({a.residue for a in polymer})
    dropped = ", ".join(f"{n} {name}" for name, n in sorted(discarded.items())) or "nothing"
    return Observation(
        ok=True,
        summary=f"Selected chains {', '.join(params.chains)} ({n_residues} residues, "
        f"{len(polymer) + len(hetero)} atoms)"
        + ("; ligands " + ", ".join(f"{lig['label']} ({lig['atoms']} atoms, "
                                    f"{lig['hydrogens']} hydrogens) in {lig['file']}"
                                    for lig in ligands)
           if ligands else "; no ligand")
        + "".join(f"; kept {kept[name]} {name} as chain {cid} after TER"
                  for name, cid in kept_chains.items())
        + f"; discarded {dropped}"
        + (f" and chains {', '.join(sorted(other_chains))}" if other_chains else "")
        + (f"; altloc {params.altloc} kept for {n_alt} atoms" if n_alt else "")
        + "".join(f"; {m}" for m in mutated)
        + (f"; built {sum(map(len, built.values()))} missing heavy atoms in "
           f"{', '.join(built)}" if built else ""),
        inputs=extra_inputs,
        artifacts=[*artifacts, map_ref],
        result=StructurePreparation(
            phase="selected", chains=params.chains, kept=dict(kept),
            n_atoms=len(polymer) + len(hetero) + sum(lig["atoms"] for lig in ligands),
            ligands=[SelectedLigand(label=lig["label"], path=artifact.path,
                                    sha256=artifact.sha256)
                     for lig, artifact in zip(ligands, artifacts[1:], strict=True)]),
        findings=[*read_findings, *advisory],
        chains=params.chains,
        chain_ids={k: v for k, v in chain_ids.items() if k != v},
        protein_atoms=len(polymer) + len(hetero),
        protein_residues=n_residues,
        kept_hetero=dict(kept),
        kept_chains=kept_chains,
        ligands=ligands,
        ligand=one["resname"] if one else None,
        ligand_chain=one["chain"] if one else None,
        ligand_resid=one["resid"] if one else None,
        ligand_atoms=one["atoms"] if one else None,
        ligand_hydrogens=one["hydrogens"] if one else None,
        mutated=mutated,
        discarded=dict(discarded),
        discarded_chains=sorted(other_chains),
        altloc=params.altloc if n_alt else None,
        altloc_atoms=n_alt,
        built_atoms=built,
        missing_atoms=lacking_atoms,
        models=deposit.models,
        residue_map=res_map,
        system_profile=profile.model_dump(exclude_defaults=True),
    )


def _ligand_findings(ligands: list[dict]) -> list[Finding]:
    """What a ligand copy as deposited says before it is parametrised: fewer heavy atoms than
    the dictionary's molecule, and no hydrogens."""
    out = []
    partial = [f"{lig['label']} ({lig['heavy_atoms']} of {lig['ccd_heavy_atoms']})"
               for lig in ligands if lig["ccd_heavy_atoms"] > lig["heavy_atoms"]]
    if partial:
        out.append(Finding(
            id="STRUCTURE_LIGAND_ATOMS_MISSING",
            message=f"{', '.join(partial)} heavy atoms of the dictionary's are in the deposit: "
            "a partially resolved ligand",
            means="parametrised as it is, it is another molecule than the one named"))
    for lig in ligands:
        out.append(_state_finding(lig))
    bare = [lig["label"] for lig in ligands if lig["hydrogens"] == 0]
    if bare:
        out.append(Finding(
            id="LIGAND_HAS_NO_HYDROGENS",
            message=f"{', '.join(bare)} as deposited carr{'ies' if len(bare) == 1 else 'y'} "
            "no hydrogens: the protonation state is not in the file"))
    return out


def _state_finding(lig: dict) -> Finding:
    """What a selection read of a ligand copy: facts only. Its protonation, tautomer and
    charge state is given to the call that parametrises it."""
    pocket = lig["state"].get("pocket_contacts")
    return Finding(
        id="LIGAND_STATE_FACTS", message=" ".join(lig["facts"]),
        details={"label": lig["label"], "pocket_contacts": (pocket or {}).get("contacts")})


