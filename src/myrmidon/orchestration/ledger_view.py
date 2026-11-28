"""One read of a study's ledger, shared by every view built from it (the report, the summary,
the position, the fit report): the events in order and what is derived from them once —
each by id, the calls, the gate refusals, the engine versions, the call that collected each
submission; and what a measuring event states, and the latest that measured a deliverable.
It holds no judgment of its own and never writes."""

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


def measured_of(ev) -> dict:
    """What a measuring event states: its typed measurement's view, or the view the event
    records where it carries no typed result."""
    return ev.result.measured() if ev.result is not None else ev.measured


def deliverable_measurement(name: str, d, events, digests, since):
    """The latest ledger event that measured the protocol's observable ``name`` (``d``) under
    an approved revision of
    the mandate, as it states it; for a deliverable stated as a call of its own, the latest
    successful call of its tool since the first approval. None when nothing measured it."""
    found = [ev for ev in events if ev.ok and ev.kind == "call"
             and "DELIVERABLE_STAGE_MISMATCH" not in ev.knowledge_refs
             and (measured_of(ev).get("deliverable") == name and ev.mandate in digests
                  if d.property else ev.tool == d.tool
                  and since is not None and ev.timestamp >= since)]
    return found[-1] if found else None
