"""The QM part of a mandate's Hamiltonian: independent physical choices, a preset optional."""

from __future__ import annotations

from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    """A field the file does not define is an edit nobody made through the harness."""

    model_config = ConfigDict(extra="forbid")


#: the angular-momentum letters a pseudopotential channel is named by
_CHANNELS = frozenset("SPDFGH")


def _unset(value: Any) -> bool:
    return value is None or value in ({}, [])


class XCAcknowledgement(_Strict):
    """The study's choice to run a potential generated with another exchange-correlation
    functional than the stage's: bound to that functional, the file's name and its bytes."""

    functional: str
    pseudopotential: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class QM(_Strict):
    """The QM part of the Hamiltonian as independent choices: a functional, potentials (a
    family, then per element a file, its LMAX and LOC, and a boundary cap's file) and a
    plane-wave cutoff. ``method`` names a preset (knowledge/methods/) whose values fill only
    what is left unset here; a per-element entry stated here wins over the preset's."""

    method: str | None = Field(default=None, exclude_if=_unset)
    functional: str | None = Field(default=None, exclude_if=_unset)
    pseudopotential_family: str | None = Field(
        default=None, exclude_if=_unset,
        validation_alias=AliasChoices("pseudopotential_family", "pseudopotentials"))
    pseudopotential_species: dict[str, str] = Field(default_factory=dict, exclude_if=_unset)
    pseudopotential_lmax: dict[str, str] = Field(default_factory=dict, exclude_if=_unset)
    pseudopotential_loc: dict[str, str] = Field(default_factory=dict, exclude_if=_unset)
    pseudopotential_boundaries: dict[str, str] = Field(default_factory=dict, exclude_if=_unset)
    cutoff_ry: float | None = None
    xc_acknowledgements: list[XCAcknowledgement] = Field(default_factory=list,
                                                         exclude_if=_unset)

    def describe(self) -> str:
        """The choices as the approval reads them: preset, functional, potentials, cutoff."""
        words = [w for w in (self.method, self.functional, self.pseudopotential_family) if w]
        words += [f"{el}={name}" for el, name in sorted(self.pseudopotential_species.items())]
        words += [f"{el} cap={name}"
                  for el, name in sorted(self.pseudopotential_boundaries.items())]
        words += [f"{el} LMAX={v}" for el, v in sorted(self.pseudopotential_lmax.items())]
        words += [f"{el} LOC={v}" for el, v in sorted(self.pseudopotential_loc.items())]
        return " ".join(words) + (f" at {self.cutoff_ry:g} Ry" if self.cutoff_ry else "")

    @model_validator(mode="after")
    def _stated(self) -> QM:
        if not self.method and not self.functional:
            raise ValueError("hamiltonian.qm needs a functional or a method preset")
        for name in ("pseudopotential_lmax", "pseudopotential_loc"):
            bad = {el: v for el, v in getattr(self, name).items()
                   if v.strip().upper() not in _CHANNELS}
            if bad:
                raise ValueError(f"{name}: {bad} is no channel letter (S, P, D, F, G, H)")
        return self
