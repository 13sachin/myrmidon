"""Method evidence read once for lookup, preview and mandate proposals."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel, Field

from myrmidon.core.manifest import Manifest, ResolvedSelection
from myrmidon.knowledge.applicability import LibrarySpecies, MethodFit, method_fit
from myrmidon.knowledge.protocols import Protocol, ProtocolStore
from myrmidon.knowledge.sources import Source, ValueBasis
from myrmidon.knowledge.stage import MethodSpec, MethodStore, TemplateStore


class ValueCard(BaseModel):
    value: Any
    rationale: str | None = None
    source: Source | None = None
    validated_on: str = "not stated"
    reference: str


class MethodCard(BaseModel):
    id: str
    reference: str
    kind: str
    title: str
    applicability: str
    elements: list[str] | None = None
    fit: MethodFit | None = None
    values: dict[str, ValueCard]
    sources: list[Source]
    library: LibrarySpecies | None = None


class ProtocolCard(BaseModel):
    reference: str
    sources: list[Source]
    stage_basis: dict[str, ValueBasis]


class MethodContext(BaseModel):
    methods: list[MethodCard] = Field(default_factory=list)
    protocol: ProtocolCard | None = None

    def compact(self) -> str:
        """Keep coverage and every value; coalesce identical validation statements."""
        lines = []
        validations: dict[str, list[str]] = {}
        for method in self.methods:
            line = method.reference.removeprefix("method:")
            if method.fit:
                line += f": covers {','.join(method.elements or [])}; {method.fit.verdict}"
                if method.fit.verdict == "incompatible":
                    line += " " + ",".join(method.fit.elements)
            cutoff = method.values.get("cutoff_ry")
            if cutoff:
                source = cutoff.source
                basis = source.kind if source else (cutoff.rationale or "harness choice")
                line += f"; cutoff {cutoff.value:g} Ry ({basis})"
            lines.append(line)
            for name, value in method.values.items():
                validation = value.validated_on
                if validation.lower().startswith("not stated"):
                    validation = "not stated"
                if value.source is None or "harness choice" in value.validated_on.lower():
                    validation += "; " + ("mandate choice" if value.reference.startswith(
                        "mandate:") else "harness choice")
                validations.setdefault(validation, []).append(name)
        if self.protocol:
            lines.append(self.protocol.reference)
        lines.append("Validation:")
        for validation, names in validations.items():
            lines.append(",".join(dict.fromkeys(names)) + ": " + validation)
        return "\n".join(lines)


    def approval_lines(self) -> list[str]:
        """The compact account plus identifiable citations and stage-length evidence."""
        lines = self.compact().splitlines()
        for method in self.methods:
            cutoff = method.values.get("cutoff_ry")
            if cutoff and cutoff.source:
                source = cutoff.source
                lines.append(f"{method.reference}#cutoff_ry: {source.text}"
                             + (f" ({source.locator})" if source.locator else ""))
        if self.protocol:
            for stage, basis in self.protocol.stage_basis.items():
                source = self.protocol.sources[basis.source] if basis.source is not None else None
                citation = ((source.locator or source.text) if source
                            else "no source; harness choice")
                lines.append(f"{stage}: {basis.rationale or 'rationale not stated'}; "
                             f"validated on: {basis.validated_on or 'not stated'}; {citation}")
        return lines


def region_elements(manifest: Manifest | None,
                    selections: Iterable[ResolvedSelection] | None) -> dict[str, int] | None:
    """The selected atoms' elements from the manifest; any unknown atom leaves the fit unknown."""
    if manifest is None or selections is None:
        return None
    atoms = {atom for selection in selections for atom in selection.atoms()}
    if not atoms:
        return None
    counts: Counter[str] = Counter()
    for ordinal in atoms:
        found = manifest.atom(ordinal)
        if found is None or found[1].element is None:
            return None
        counts[found[1].element] += 1
    return dict(counts)


def method_context(methods: Iterable[MethodSpec], protocol: Protocol | None = None,
                   manifest: Manifest | None = None, *,
                   selections: Iterable[ResolvedSelection] | None = None,
                   elements: Mapping[str, int] | None = None,
                   libraries: Mapping[str, LibrarySpecies] | None = None,
                   choices: Mapping[str, Mapping[str, tuple[Any, str]]] | None = None
                   ) -> MethodContext:
    """Build cards from loaded knowledge and facts; no tool context or state is written."""
    elements = elements if elements is not None else region_elements(manifest, selections)
    cards = []
    for method in methods:
        library = (libraries or {}).get(method.id, LibrarySpecies(elements=None))
        cards.append(MethodCard(
            id=method.id, reference=f"method:{method.ref}", kind=method.kind,
            title=method.title, applicability=method.applicability, elements=method.elements,
            fit=method_fit(method, elements, library) if method.kind == "qm" else None,
            library=library if method.kind == "qm" else None,
            values={key: ValueCard(value=value.value, rationale=value.rationale,
                                  source=method.sources[value.source]
                                  if value.source is not None else None,
                                  validated_on=value.validated_on or "not stated",
                                  reference=f"method:{method.ref}#{key}")
                    for key, value in method.parameters.items()}, sources=method.sources))
    for card in cards:
        for name, (value, origin) in (choices or {}).get(card.id, {}).items():
            if origin.startswith("mandate:"):
                card.values[name] = ValueCard(value=value, rationale="mandate choice",
                                              reference=origin)
    return MethodContext(methods=cards, protocol=ProtocolCard(
        reference=f"protocol:{protocol.ref}", sources=protocol.sources,
        stage_basis=protocol.stage_basis) if protocol else None)


def knowledge_exists(reference: str, *, methods: MethodStore | None = None,
                     protocols: ProtocolStore | None = None,
                     templates: TemplateStore | None = None) -> bool:
    """Resolve an exact loaded version and optional parameter; never substitute another version."""
    match = re.fullmatch(r"(method|protocol|template):(.+)@v(\d+)(?:#(.+))?", reference)
    if match is None:
        return False
    kind, name, version, parameter = match.groups()
    store = {"method": methods, "protocol": protocols, "template": templates}[kind]
    if store is None:
        return False
    try:
        item = store.get(name)
    except KeyError:
        return False
    return (str(item.version) == version
            and (parameter is None or parameter in getattr(item, "parameters", {})))
