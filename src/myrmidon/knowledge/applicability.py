"""A method's element coverage against a region and its installed species."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from myrmidon.core.validation import Finding

if TYPE_CHECKING:
    from myrmidon.knowledge.stage import MethodSpec


class LibrarySpecies(BaseModel):
    """Species available for one method family; None means the library is unknown."""

    elements: set[str] | None
    path: str | None = None
    reason: str = ""
    findings: list[Finding] = Field(default_factory=list)


class MethodFit(BaseModel):
    verdict: Literal["compatible", "incompatible", "unknown"]
    elements: list[str] = Field(default_factory=list)
    reason: str


def method_fit(method: MethodSpec, elements: Mapping[str, int] | None,
               library: LibrarySpecies) -> MethodFit:
    """Known unsupported elements refuse a fit; unavailable evidence stays unknown."""
    if not elements:
        return MethodFit(verdict="unknown", reason="The region's elements are unknown.")
    missing = sorted(set(elements) - set(method.elements or []))
    if missing:
        return MethodFit(verdict="incompatible", elements=missing,
                         reason="The method does not cover these elements.")
    if library.elements is None:
        return MethodFit(verdict="unknown", elements=sorted(elements),
                         reason=library.reason or "The installed species are unknown.")
    missing = sorted(set(elements) - library.elements)
    if missing:
        return MethodFit(verdict="incompatible", elements=missing,
                         reason="The method's species files are absent from the library.")
    return MethodFit(verdict="compatible", elements=sorted(elements),
                     reason="The method covers the region and its species files are present.")
