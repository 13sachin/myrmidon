from time import monotonic

import pytest

from myrmidon.console import THINGS
from myrmidon.core.mandate import holding
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.execution.backend import JobSpec, JobState, JobStatus
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.server.agent import workflow
from myrmidon.server.agent.loop import AgentLoop, Episode, StopReason
from myrmidon.server.agent.transcript import Transcript
from myrmidon.server.relay import Ceiling, Relay


def test_native_counters_and_shared_workflow_spend(ctx, tmp_path):
    ctx.config.session.max_tokens = 500
    loop = AgentLoop("local", ctx, max_turns=7, token_budget=90, billed_budget=130,
                     wall_clock_s=240, transcript_dir=tmp_path)
    episode = Episode(episode_id="lead", model="local", task="", stop_reason=StopReason.MAX_TURNS,
                      n_turns=2, new_tokens=53, prompt_tokens=87, completion_tokens=12)
    for name, count in [("review", 70), ("lead", 99)]:
        Transcript(tmp_path, name).emit("model_call", response={"usage": {"prompt_tokens": count}})
    loop.transcript = Transcript(tmp_path, "lead")
    loop.transcript.emit(workflow.ALLOWANCE_EVENT)
    thing = THINGS["session"](ctx, loop=loop, episode=episode, started=monotonic() - 10,
                              workflow=workflow)
    show = thing.ask("show")
    limits = show.out.values["ceilings"]
    assert limits["turns"] == {"limit": 7, "used": 2, "left": 5}
    assert limits["wall_s"]["limit"] == 240
    assert 10 <= limits["wall_s"]["used"] <= 240
    assert limits["wall_s"]["left"] == 240 - limits["wall_s"]["used"]
    assert show.cost.tokens_left == {"once": 37, "billed": 31, "workflow": 331}
    assert limits["workflow"] == {"limit": 500, "used": 169, "left": 331}
    assert limits["consecutive_stops"]["left"] == workflow.MAX_ALLOWANCE_STOPS - 1
    assert thing.ask("do").cost == thing.ask("describe").cost == show.cost
    episode.new_tokens = 100
    assert thing.ask("show").cost.tokens_left["once"] == 0
    episode.tokens_known = False
    native = THINGS["session"](ctx, loop=loop, episode=episode).ask("show")
    assert native.cost.tokens_left == {"once": "unknown", "billed": "unknown"}
    assert native.out.values["ceilings"]["wall_s"]["left"] == "unknown"


def test_relay_reservations_and_changes_to_limits(ctx, tmp_path):
    relay = Relay({}, {}, "", "", Ceiling(120, 80), usage=tmp_path / "usage")
    thing = THINGS["session"](ctx, relay=relay)
    relay.ceiling.settle(0, 40, 17)
    relay.ceiling.reserve(30, 1)
    before = relay.limits()
    with pytest.raises(TypeError):
        before["billed"] = None
    relay.ceiling.raise_to(140, 90)
    assert before["billed"].left == 50
    answer = thing.ask("show")
    assert answer.cost.tokens_left == {"billed": 70, "uncached": 73}
    assert answer.out.values["ceilings"]["billed"]["held"] == 30
    relay.record()
    client = THINGS["session"](ctx, usage=relay.usage)
    limits = client.ask("show").out.values["ceilings"]
    assert (limits["billed"]["limit"], limits["billed"]["used"]) == (140, 40)
    assert limits["billed"]["held"] == limits["billed"]["left"] == "unknown"
    assert limits["once"]["used"] == limits["turns"]["used"] == "unknown"
    assert limits["uncached"]["left"] == 73
    assert limits["billed"]["unspent"] == 100
    relay.usage.write_text("null")
    assert client.ask("show").cost.tokens_left["uncached"] == "unknown"
    relay.usage.unlink()
    assert client.ask("show").cost.tokens_left["billed"] == "unknown"


def test_session_uses_recorded_charges_without_touching_the_ledger(ws_ctx, nvt_system):
    ws = ws_ctx.workspace
    approval = holding(ws)
    store = open_jobstore(ws)
    spec = JobSpec(argv=[], cwd=ws.root)
    meta = {"mandate": approval.digest, "core_h_estimate": 3}
    job = store.add("local", "first", spec, meta={**meta, "core_h_billed": 2})
    store.update(job, JobState.COMPLETED)
    store.add("local", "second", spec, meta=meta)
    ws.ledger.append(ProvenanceEvent(tool="stage_run", kind="gate_refused", ok=False))
    before = ws.ledger.path.read_bytes()
    answer = THINGS["session"](ws_ctx).ask("show")
    assert ws.ledger.path.read_bytes() == before
    values = answer.out.values
    assert values["calls"]["stage_run"] == values["refusals"] == 1
    assert (values["booked"], values["settled"]) == (6, 2)
    assert answer.cost.core_h_left == values["bookable"] == approval.ceiling_core_h - 5
    assert values["sandbox"] == ws_ctx.config.sandbox.mode


def test_session_without_a_counter_source(ctx):
    thing = THINGS["session"](ctx)
    answer = thing.ask("show")
    assert answer.state["route"] == "unknown"
    assert answer.out.values["calls"] == "unknown"
    assert answer.out.values["configured"]["max_tokens"] == ctx.config.session.max_tokens
    descriptions = thing.ask("describe").out.values["ceilings"]
    for name, counter in answer.out.values["ceilings"].items():
        assert counter["used"] == counter["left"] == "unknown"
        assert set(descriptions[name]) == {"counts", "configured", "reached"}


@pytest.mark.parametrize("method,reported,charge", [
    ("elapsed_s", 3660, 1.017),
    ("accounting", JobStatus(state=JobState.COMPLETED, execution_s=1800), 0.5),
    ("accounting", None, 1),
])
def test_unsettled_job(ws_ctx, nvt_system, monkeypatch, method, reported, charge):
    from myrmidon.execution.gate import _within

    ws = ws_ctx.workspace
    approval = holding(ws)
    store = open_jobstore(ws)
    monkeypatch.setattr(ws_ctx.backend, method, lambda handle, spec: reported, raising=False)
    job = store.add(ws_ctx.backend.name, "first", JobSpec(argv=[], cwd=ws.root),
                    meta={"mandate": approval.digest, "core_h_estimate": 1})
    store.update(job, JobState.COMPLETED)
    before = store.get(job)
    left = THINGS["session"](ws_ctx).ask("show").cost.core_h_left
    assert store.get(job) == before
    result, = _within(ws_ctx, approval, left, [], gpus=0)
    assert store.get(job).meta.get("core_h_billed", 1) == charge
    assert result.id == "MANDATE_WITHIN"
    assert left == approval.ceiling_core_h - charge


@pytest.mark.parametrize("spend,recorded,left,stop", [
    (100, 100, 0, StopReason.TOKEN_CEILING), (130, 100, 30, None), (400, 490, 10, None),
])
def test_workflow_spend_limit(ctx, tmp_path, spend, recorded, left, stop):
    ctx.config.session.max_tokens = 500
    loop = AgentLoop("local", ctx, spend_limit=spend, billed_budget=500, transcript_dir=tmp_path)
    episode = Episode(episode_id="lead", model="local", task="", stop_reason=StopReason.MAX_TURNS,
                      n_turns=1, prompt_tokens=90, completion_tokens=10)
    loop.transcript = Transcript(tmp_path, "lead")
    loop.transcript.emit("model_call", response={"usage": {"prompt_tokens": recorded}})
    assert loop._tokens_spent(episode) == stop
    native = THINGS["session"](ctx, loop=loop, episode=episode).ask("show")
    assert native.cost.tokens_left["spend"] == spend - 100
    assert native.cost.tokens_left["billed"] == native.cost.tokens_left["once"] == spend - 100
    show = THINGS["session"](ctx, loop=loop, episode=episode, workflow=workflow).ask("show")
    assert show.cost.tokens_left["workflow"] == left
    assert show.cost.tokens_left["billed"] == show.cost.tokens_left["once"] == left
    assert show.out.values["ceilings"]["workflow"]["left"] == left
