from types import SimpleNamespace as NS

import pytest

from myrmidon.core.lineage import Lineage, satisfies

# (a value as a file writes it, the researcher's constraint, met)
CONSTRAINTS = [
    ("300 300", 300, True),
    ("300 310", 300, False),
    ("no", False, True),
    ("yes", False, False),
    ("500. 300. 30.", "500 300 30", True),
    ("0.002", {"max": 0.001}, False),
    ("0.001", [0.001, 0.0005], True),
    ("h-bonds", "H-bonds", True),
]


@pytest.mark.parametrize("value,constraint,met", CONSTRAINTS)
def test_a_decision_reads_the_value_as_the_engine_writes_it(value, constraint, met):
    assert satisfies(value, constraint) is met


def _chain(segments: int) -> list:
    """A chain of restarts, each segment reading both files of the one before."""
    events = [NS(event_id="e0", tool="t", ok=True, kind="call", knowledge_refs=[],
                 inputs=[NS(path="sys", role="structure", sha256="S")],
                 outputs=[NS(path="a0", sha256="a0"), NS(path="b0", sha256="b0")])]
    for n in range(1, segments):
        events.append(NS(event_id=f"e{n}", tool="t", ok=True, kind="call",
                         knowledge_refs=[], inputs=[
                             NS(path=f"a{n-1}", role="restart", sha256=f"a{n-1}"),
                             NS(path=f"b{n-1}", role="geometry", sha256=f"b{n-1}")],
                         outputs=[NS(path=f"a{n}", sha256=f"a{n}"),
                                  NS(path=f"b{n}", sha256=f"b{n}")]))
    return events


def test_the_walk_is_linear_in_a_chain_of_restarts():
    """Without memoizing, the walk doubles per segment."""
    events = _chain(60)
    lin = Lineage(NS(ledger=NS(events=lambda: iter(events))),
                  lambda tool, param: {"structure": "structure"}.get(param, "restart"),
                  identity={"structure", "restart"}, parameters=set())
    verdict = lin.fits("a59", "a59", "restart", {"S"})
    assert (verdict.ok, verdict.reached, len(lin._memo) <= 120) == (True, True, True)


def _run(ok: bool, refs: list[str]) -> Lineage:
    def ev(eid, tool, inputs, outputs, ok=True, refs=()):
        return NS(event_id=eid, tool=tool, ok=ok, kind="call", knowledge_refs=list(refs),
                  inputs=[NS(path=p, role=r, sha256=p) for p, r in inputs],
                  outputs=[NS(path=p, sha256=p) for p in outputs])

    events = [ev("e1", "grompp", [("sys.gro", "structure")], ["md.tpr"]),
              ev("e2", "mdrun", [("md.tpr", "tpr")], []),
              ev("e3", "job_status", [], ["md.cpt"], ok=ok, refs=["collects:e2", *refs])]
    kinds = {"structure": "structure", "tpr": "tpr"}
    return Lineage(NS(ledger=NS(events=lambda: iter(events))),
                   lambda tool, param: kinds.get(param), identity={"structure", "checkpoint"},
                   parameters=set())


# (whether the run's collection ended well, what it says, whether its checkpoint descends from
# the system): a run stopped at its walltime still wrote its checkpoint from what was
# submitted; one whose node read other inputs than were submitted wrote it from nothing on
# record
COLLECTIONS = [(True, [], True), (False, [], True), (False, ["RECEIPT_INPUT_CHANGED"], False)]


@pytest.mark.parametrize("ok,refs,reached", COLLECTIONS)
def test_a_runs_checkpoint_is_its_submissions_however_it_ended(ok, refs, reached):
    verdict = _run(ok, refs).fits("md.cpt", "md.cpt", "checkpoint", {"sys.gro"})
    assert (verdict.ok and verdict.reached) is reached
