"""The chemistry of atoms and residues the readers share: element identities and
conventional atomic masses (elements.json), and what a residue name is where
residuetypes.dat is silent: lipids, cofactors, ions (residues.yaml).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import yaml

_DATA = json.loads((Path(__file__).parent / "elements.json").read_text())

ATOMIC_NUMBERS = {element: row["atomic_number"] for element, row in _DATA["elements"].items()}

ELEMENTS = tuple(ATOMIC_NUMBERS)


def element_from_mass(mass: float | None) -> str | None:
    """A unique conventional-mass match within the table's rounding tolerance, else unknown.

    Missing or unmatched masses stay unknown, with no fallback to atom names.
    """
    if mass is None or mass <= 0:
        return None
    matches = [element for element, row in _DATA["elements"].items()
               if abs(mass - row["mass_u"]) <= _DATA["mass_tolerance_u"]]
    return matches[0] if len(matches) == 1 else None

FILE = Path(__file__).parent / "residues.yaml"


@cache
def residue_classes() -> dict[str, str]:
    """residue name (upper case) -> the subsystem kind it belongs to."""
    data = yaml.safe_load(FILE.read_text())
    return {name.upper(): kind for kind in ("membrane", "cofactor", "ions")
            for name in data.get(kind, [])}


@cache
def salt_names() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the cation's names, the anion's names) of the salt a build adds when no ions are
    named, as force fields' ions.itp files name the molecules."""
    salt = yaml.safe_load(FILE.read_text()).get("salt", {})
    return tuple(salt.get("positive", ())), tuple(salt.get("negative", ()))


@cache
def _protonation_families() -> tuple[frozenset[str], ...]:
    """Each residue's names under one force-field family: its standard name and the names
    of its protonation states."""
    table = yaml.safe_load(FILE.read_text()).get("protonation_variants", {})
    return tuple(frozenset([base, *names]) for family in table.values()
                 for base, names in family.items())


def protonation_variant(old: str, new: str) -> bool:
    """Whether ``new`` names another protonation state of the residue ``old`` names, under
    one force-field family: a rename, not a mutation."""
    old, new = old.upper(), new.upper()
    return old != new and any({old, new} <= names for names in _protonation_families())


def proton_sites(form: str) -> tuple[str, ...]:
    """The heavy atoms of a residue form that can carry its proton, the force field
    template's own last; empty for a form with one place for it."""
    table = yaml.safe_load(FILE.read_text()).get("proton_sites", {})
    return tuple(table.get(form.upper(), ()))


def solvent_template(water: str) -> str:
    """The solvent coordinate file a box is filled with for this water model."""
    table = yaml.safe_load(FILE.read_text()).get("solvent_templates", {})
    return table.get(water.lower(), table.get("three_site", "spc216.gro"))


@cache
def water_names() -> frozenset[str]:
    """Water residue and molecule names used by deposited structures and force fields."""
    return frozenset(name.upper() for name in yaml.safe_load(FILE.read_text()).get("water", []))
