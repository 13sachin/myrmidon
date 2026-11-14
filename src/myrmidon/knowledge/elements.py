"""Element identities and conventional atomic masses shared by engine readers."""

import json
from pathlib import Path

_DATA = json.loads(Path(__file__).with_suffix(".json").read_text())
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
