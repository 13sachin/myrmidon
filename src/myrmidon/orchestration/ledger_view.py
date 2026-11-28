"""One read of a study's ledger, shared by every view built from it (the report, the summary,
the position, the fit report): the events in order and what is derived from them once —
each by id, the calls, the gate refusals, the engine versions, the call that collected each
submission. It holds no judgment of its own and never writes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from myrmidon.core.lineage import COLLECTS
from myrmidon.core.provenance import ProvenanceEvent


@dataclass(frozen=True)
class LedgerView:
    events: tuple[ProvenanceEvent, ...]

    def __post_init__(self):
        object.__setattr__(self, "events", tuple(self.events))

    @classmethod
    def read(cls, ws) -> LedgerView:
        return cls(ws.ledger.events())

    @cached_property
    def by_id(self) -> dict[str, ProvenanceEvent]:
        return {e.event_id: e for e in self.events}

    @cached_property
    def order(self) -> dict[str, int]:
        """Each event's place in the ledger."""
        return {e.event_id: i for i, e in enumerate(self.events)}

    @cached_property
    def calls(self) -> list[ProvenanceEvent]:
        return [e for e in self.events if e.kind == "call"]

    @cached_property
    def refusals(self) -> list[ProvenanceEvent]:
        return [e for e in self.events if e.kind == "gate_refused"]

    @cached_property
    def engine_versions(self) -> dict[str, str]:
        """Each engine's version as the latest event that names it recorded."""
        versions: dict[str, str] = {}
        for e in self.events:
            versions.update(e.engine_versions)
        return versions

    @cached_property
    def myrmidon_version(self) -> str:
        """The harness version the latest event that names one ran."""
        return next((e.myrmidon_version for e in reversed(self.events) if e.myrmidon_version),
                    "")

    @cached_property
    def collections(self) -> dict[str, ProvenanceEvent]:
        """submission event id -> the latest call that collected it (``collects:<id>``)."""
        collected = {}
        for e in self.calls:
            for ref in e.knowledge_refs:
                if ref.startswith(COLLECTS):
                    collected[ref.removeprefix(COLLECTS)] = e
        return collected
