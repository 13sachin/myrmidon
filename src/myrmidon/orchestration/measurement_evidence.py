"""Pure ledger readers shared by study reports and position views."""

def measured_of(ev) -> dict:
    """What a measuring event states: its typed measurement's view, or the view the event
    records where it carries no typed result."""
    return ev.result.measured() if ev.result is not None else ev.measured


def deliverable_measurement(d, events, digests, since):
    """The latest ledger event that measured deliverable ``d`` under an approved revision of
    the mandate, as it states it; for a deliverable stated as a call of its own, the latest
    successful call of its tool since the first approval. None when nothing measured it."""
    found = [ev for ev in events if ev.ok and ev.kind == "call"
             and "DELIVERABLE_STAGE_MISMATCH" not in ev.knowledge_refs
             and (measured_of(ev).get("deliverable") == d.name and ev.mandate in digests
                  if d.property else ev.tool == d.tool
                  and since is not None and ev.timestamp >= since)]
    return found[-1] if found else None
