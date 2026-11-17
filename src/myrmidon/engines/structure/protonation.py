"""A deposited molecule's protonation: its hydrogens and charges as stated, as the
chemical component dictionary bonds them, and as Open Babel completes them by valence or
for a pH."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from myrmidon.core.tool import Refused, ToolContext
from myrmidon.engines import process
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure.prepare import parse_pdb_atoms, pdb_atom_line
from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS
from myrmidon.text import tail

#: atomic numbers of the elements GAFF and GAFF2 type: a small organic molecule's
ATOMIC_NUMBER = {e.upper(): ATOMIC_NUMBERS[e] for e in
                 ("H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I")}

ATOMIC_NUMBER["D"] = ATOMIC_NUMBERS["H"]


def _complete_pdb(text: str, source: str = "PDB structure"):
    """A complete molecule for geometry/charge work, or an explicit read refusal."""
    reading = parse_pdb_atoms(text)
    if reading.unread:
        raise Refused(reading.findings(source))
    return reading.value


def hydrogen_count(path: Path) -> int | None:
    if path.suffix.lower() != ".pdb":
        return None
    atoms, _, _ = _complete_pdb(path.read_text(errors="replace"), str(path))
    return sum(a.element in ("H", "D") for a in atoms)


def _stated_elements(path: Path) -> list[str] | None:
    """The element of each atom of a PDB molecule, as its element column states it; None for
    another format or a record without the column (a name such as CL1 does not say whether
    it is chlorine)."""
    if path.suffix.lower() != ".pdb":
        return None
    atoms, _, _ = _complete_pdb(path.read_text(errors="replace"), str(path))
    elements = [a.element if a.element_stated else None for a in atoms]
    return elements if atoms and None not in elements else None


def nuclear_charge(path: Path) -> int | None:
    """The sum of a PDB molecule's atomic numbers: its electron count when neutral. None
    when its elements are not all stated, or one is outside ATOMIC_NUMBER."""
    elements = _stated_elements(path)
    if elements is None or any(e not in ATOMIC_NUMBER for e in elements):
        return None
    return sum(ATOMIC_NUMBER[e] for e in elements)


def atoms_differ(atoms, entry: dict) -> tuple[list[str], list[str]]:
    """(the deposit's heavy atoms the dictionary does not name, the dictionary's heavy atoms
    the deposit lacks), by atom name."""
    deposited = {a.name.strip() for a in atoms if a.element not in ("H", "D")}
    named = {a[0] for a in entry.get("atoms", []) if a[1] not in ("H", "D")}
    return sorted(deposited - named), sorted(named - deposited)


def bonds_without_protonation(entry: dict) -> bool:
    """Whether the dictionary's bond orders hold whatever the protonation: the entry states
    every bond's order, its reference charge and every atom's charge, and its hydrogens when
    it has charged atoms (without them it cannot say which cation is protonated), its atoms'
    charges add up to that charge, and none of them sets the protonation
    (``knowledge.databases.protonation_charges``, which looks one bond away)."""
    from myrmidon.knowledge.databases import atom_charges_account, protonation_charges

    atoms = entry.get("atoms", [])
    charged = any(a[2] for a in atoms)
    if any(order is None for _, _, order in entry.get("bonds", [])) or (
            charged and not any(a[1] in ("H", "D") for a in atoms)):
        return False
    return atom_charges_account(entry) == "yes" and not protonation_charges(entry)


def bonded_sdf(text: str, entry: dict, *, source: str = "PDB structure") -> str:
    """A deposited molecule's heavy atoms in an SDF that states the dictionary's bond orders
    and its atoms' formal charges, in the deposit's atom order: what Open Babel completes by
    valence or for a pH, for an entry whose charges set no protonation
    (``bonds_without_protonation``)."""
    atoms, _, _ = _complete_pdb(text, source)
    heavy = [a for a in atoms if a.element not in ("H", "D")]
    index = {a.name.strip(): i for i, a in enumerate(heavy, start=1)}
    bonds = [(index[x], index[y], order) for x, y, order in entry["bonds"]
             if x in index and y in index]
    rows = [f"{a.x:10.4f}{a.y:10.4f}{a.z:10.4f} {a.element.capitalize():<3s} 0  0  0  0  0  0"
            for a in heavy]
    charged = [(index[a[0]], int(a[2])) for a in entry["atoms"] if a[0] in index and a[2]]
    charges = [f"M  CHG{len(chunk):3d}" + "".join(f"{i:4d}{q:4d}" for i, q in chunk)
               for chunk in (charged[k:k + 8] for k in range(0, len(charged), 8))]
    return "\n".join([heavy[0].resname, "  myrmidon", "",
                       f"{len(heavy):3d}{len(bonds):3d}  0  0  0  0  0  0  0  0999 V2000",
                       *rows, *(f"{i:3d}{j:3d}{o:3d}  0" for i, j, o in bonds),
                       *charges, "M  END", "$$$$"]) + "\n"


def named_as_deposited(text: str, deposited: str, *, source: str = "PDB structure",
                       deposited_source: str = "deposited PDB structure") -> str:
    """Open Babel's output from a bonded SDF, its heavy atoms (first, in the deposit's order)
    given back the deposit's names and residue; as written when its heavy atoms are not the
    deposit's elements in order."""
    atoms, _, _ = _complete_pdb(deposited, deposited_source)
    heavy = [a for a in atoms if a.element not in ("H", "D")]
    made, _, _ = _complete_pdb(text, source)
    if [a.element for a in made[:len(heavy)]] != [a.element for a in heavy]:
        return text  # not the deposit's order: its own names, rather than another atom's
    first = heavy[0]
    out = []
    for i, a in enumerate(made):
        name = heavy[i].name.strip() if i < len(heavy) else a.name
        out.append(pdb_atom_line(i + 1, name, first.resname, first.chain, first.resseq,
                                 first.icode, a.xyz, a.element, record="HETATM"))
    return "\n".join([*out, "END"]) + "\n"


def _session_env(ctx: ToolContext, info) -> dict[str, str]:
    """The environment a quick call of acpype's tools runs in: their directory first on the
    PATH, threads held to the session's cores."""
    return {**os.environ,
            "PATH": str(Path(info.path).parent) + os.pathsep + os.environ.get("PATH", ""),
            "OMP_NUM_THREADS": str(ctx.config.session.max_cores)}


def open_babel_hydrogens(ctx: ToolContext, given: Path, entry: dict, out: Path,
                         ph: float | None, env: dict[str, str], timeout: float):
    """Open Babel's hydrogens for a molecule, written to ``out``: every valence filled, or
    for a pH. It reads the dictionary's bond orders and charges when the entry's atoms are the
    deposit's and its reference form sets no protonation (``bonds_without_protonation``): a
    deposit states none, and Open Babel guessing them from geometry can misread a double
    bond. (the call's outcome, its argv, the file it read, the charge of the formal charges
    it was given, the sum of the formal charges it wrote: ``written_charge``, and the
    hydrogens it bonded to each heavy atom, in the order written: ``attached_hydrogens``)."""
    deposited = given.read_text(errors="replace")
    read, charge = given, 0
    if (given.suffix.lower() == ".pdb" and entry.get("atoms")
            and bonds_without_protonation(entry)
            and not any(atoms_differ(_complete_pdb(deposited, str(given))[0], entry))):
        read = out.with_name(f"{out.stem}_bonds.sdf")
        read.write_text(bonded_sdf(deposited, entry, source=str(given)))
        charge = sum(a[2] for a in entry["atoms"] if a[1] not in ("H", "D"))
    obabel = shutil.which("obabel", path=env["PATH"]) or "obabel"
    argv = [obabel, str(read), "-O", str(out)]
    argv += ["-p", f"{ph:g}"] if ph is not None else ["-h"]
    proc = process.run(ctx, "obabel", argv, out.parent, env=env, timeout=timeout)
    written = attached = None
    if proc.returncode == 0 and out.is_file():
        made = out.read_text(errors="replace")
        written, attached = written_charge(made), attached_hydrogens(made)
        if read != given:
            out.write_text(named_as_deposited(made, deposited, source=str(out),
                                              deposited_source=str(given)))
    return proc, argv, read, charge, written, attached


def attached_hydrogens(text: str) -> list[int] | None:
    """The hydrogens bonded to each heavy atom of a PDB molecule, in the order its heavy
    atoms are written, from its CONECT records; None when a record is unread or a hydrogen
    is bonded to no heavy atom or to several there (the file states no such bonds)."""
    reading = parse_pdb_atoms(text)
    if reading.unread:
        return None
    atoms = reading.value[0]
    heavy = {a.serial: i for i, a in enumerate(a for a in atoms if a.element not in ("H", "D"))}
    hydrogens = {a.serial for a in atoms if a.element in ("H", "D")}
    bonded: dict[int, set[int]] = {serial: set() for serial in hydrogens}
    for ln in text.splitlines():
        if not ln.startswith("CONECT"):
            continue
        ids = [int(ln[i:i + 5]) for i in range(6, len(ln.rstrip()), 5)
               if ln[i:i + 5].strip().isdigit()]
        for other in ids[1:]:
            for h, x in ((ids[0], other), (other, ids[0])):
                if h in hydrogens and x in heavy:
                    bonded[h].add(x)
    if any(len(partners) != 1 for partners in bonded.values()):
        return None
    counts = [0] * len(heavy)
    for partners in bonded.values():
        counts[heavy[next(iter(partners))]] += 1
    return counts


def written_charge(text: str) -> int | None:
    """The sum of the formal charges a PDB file's atom records state in columns 79-80
    (``1+``, ``2-``; blank is 0); None when one of them is not a charge."""
    total = 0
    for ln in text.splitlines():
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        field = ln[78:80].strip()
        if not field:
            continue
        m = re.fullmatch(r"(\d)([+-])", field)
        if m is None:
            return None
        total += int(m.group(1)) * (1 if m.group(2) == "+" else -1)
    return total


def _open_babel_form(ctx: ToolContext, path: Path, entry: dict, ph: float | None, info,
                     reading: Reading, section: str) -> dict | None:
    """Open Babel's hydrogens on a deposited molecule, every valence filled (``ph`` None) or
    for a pH: ``hydrogens``, ``nuclear_charge`` of the output, ``given`` (the formal charges
    it was given), ``written`` (those it wrote) and ``by``; None, with the reason skipped on
    ``reading``, when it fails."""
    import tempfile

    flag = f"-p {ph:g}" if ph is not None else "-h"
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / path.name
        try:
            proc, _, read, charge, written, attached = open_babel_hydrogens(
                ctx, path, entry, out, ph, _session_env(ctx, info),
                ctx.config.session.max_minutes * 60)
        except (OSError, process.TimeoutExpired) as exc:
            reading.skip(section, str(path), str(exc))
            return None
        if proc.returncode != 0 or not out.is_file():
            reading.skip(section, tail(proc.stderr, 3),
                         f"conversion produced no readable structure (exit {proc.returncode})")
            return None
        names = [a.name.strip() for a in _complete_pdb(out.read_text(errors="replace"),
                                                       str(out))[0]
                 if a.element not in ("H", "D")]
        return {"hydrogens": hydrogen_count(out), "nuclear_charge": nuclear_charge(out),
                "given": charge, "written": written,
                "attached": dict(zip(names, attached, strict=True))
                if attached is not None and len(attached) == len(names)
                and len(set(names)) == len(names) else None,
                "by": f"Open Babel {flag} on the dictionary's bond orders and charges"
                if read != path else
                f"Open Babel {flag} on bond orders it perceives from the deposited geometry"}


def _closed_shell_charge(form: dict, charge: int | None) -> str | None:
    """Why a form's charge cannot stand: unstated hydrogens or elements, or an odd number of
    electrons at that charge (a group whose charge Open Babel did not state); None when it
    is a closed shell."""
    if charge is None or form["hydrogens"] is None or form["nuclear_charge"] is None:
        return "the formal charges, hydrogens or elements of the form are not stated"
    if (form["nuclear_charge"] - charge) % 2:
        return (f"{form['hydrogens']} hydrogens at charge {charge:+d} leave an odd number of "
                "electrons: a group's charge is not stated")
    return None


def valence_form(ctx: ToolContext, path: Path, entry: dict,
                 ph: float | None = None) -> Reading[dict | None]:
    """The deposited heavy atoms of a molecule as Open Babel completes them, from the same
    bond orders (``by`` says which it read): ``by_valence``, every valence filled, as
    hydrogens 'add_by_valence' fills them; and with a ``ph``, ``at_ph``, Open Babel's pH
    model at that pH, as 'add_at_ph' does (with its ``ph``). Each form's ``hydrogens`` are
    counted in Open Babel's output and its ``charge`` is the formal charges Open Babel wrote
    there (those it was given, for a filled form whose written charges are not readable),
    held to a closed shell. The pH form's charge is also the filled form's plus the protons
    the model added, when the filled form's charge stands: its heavy atoms are the filled
    form's and it moved protons only. A charge that does not stand is None with its
    ``reason``; a pH form that does not is unread (section ``ph_form``, ``at_ph`` None).
    None where the filled form cannot be computed here: no acpype (whose Open Babel it is),
    a file that is not PDB, Open Babel failing."""
    reading = Reading(None)
    info = ctx.engines.get("acpype")
    if info is None or not info.available:
        reading.skip("valence_form", str(path), "acpype environment unavailable")
        return reading
    if path.suffix.lower() != ".pdb":
        reading.skip("valence_form", str(path), "unsupported structure format")
        return reading
    filled = _open_babel_form(ctx, path, entry, None, info, reading, "valence_form")
    if filled is None:
        return reading
    charge = filled["given"] if filled["written"] is None else filled["written"]
    why = _closed_shell_charge(filled, charge)
    reading.value = {"by_valence": {"hydrogens": filled["hydrogens"],
                                    "attached": filled["attached"],
                                    "charge": None if why else charge, "by": filled["by"],
                                    **({"reason": why} if why else {})},
                     "at_ph": None}
    if ph is None:
        return reading
    at_ph = _open_babel_form(ctx, path, entry, ph, info, reading, "ph_form")
    if at_ph is None:
        return reading
    problem = _closed_shell_charge(at_ph, at_ph["written"])
    if problem is None and why is None:
        added = at_ph["hydrogens"] - filled["hydrogens"]
        if at_ph["nuclear_charge"] - added != filled["nuclear_charge"]:
            problem = ("its heavy atoms are not the filled form's: the pH model changed more "
                       "than protons")
        elif at_ph["written"] != charge + added:
            problem = (f"its formal charges sum to {at_ph['written']:+d} and the {added:+d} "
                       f"protons it added give {charge + added:+d}: the pH model changed more "
                       "than protons")
    if problem is not None:
        reading.skip("ph_form", at_ph["by"], f"the pH form: {problem}")
    else:
        reading.value["at_ph"] = {"ph": ph, "hydrogens": at_ph["hydrogens"],
                                  "attached": at_ph["attached"],
                                  "charge": at_ph["written"], "by": at_ph["by"]}
    return reading
