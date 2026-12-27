"""Researcher actions at the end of a conducted workflow."""

import json
import shlex

import pytest
from tests.conftest import sign
from tests.workflow import test_conductor as recorded

from myrmidon.orchestration.conductor import conduct, read_role_results
from myrmidon.orchestration.lab import study_card

study = recorded.study


def test_approval_until_signed(study, tmp_path):
    ctx, files, _ = study
    root = ctx.workspace.root
    groups = recorded.script(files)

    def run(assignments, resume=False):
        runner = recorded.ScriptedRunner(assignments, tmp_path, root)
        result = conduct(ctx, recorded.QUESTION, runner=runner, resume=resume)
        assert result.attention == study_card(root, root.parent, ctx=ctx).attention
        return result.attention

    item, = run(groups[:4])
    assert (item.kind, item.owner, item.source) == ("approval", "researcher", "mandate.yaml")
    assert shlex.split(item.hint) == ["myrmidon", "approve", "--study", str(root)]
    assert item.hint in (root / "STATUS.md").read_text()
    assert run([], resume=True) == [item]
    sign(ctx)
    assert run(groups[4:], resume=True) == []


def test_role_limit(study, tmp_path):
    ctx, _, _ = study

    class OverLimit:
        def run(self, request, cancel):
            trace = tmp_path / f"{request.assignment_id}.json"
            usage = {"model_calls": request.limits.model_calls + 1,
                     "prompt_tokens": 100, "completion_tokens": 50, "cached_tokens": 0}
            trace.write_text(json.dumps(usage))
            return recorded.RoleResult("completed", "", "Finished.", usage, str(trace))

    stopped = conduct(ctx, recorded.QUESTION, runner=OverLimit())
    item, = stopped.attention
    assert (item.kind, item.owner) == ("limit", "researcher")
    # the lead was asked again in new sessions up to the cap, which is what waits
    assert [r.reason for r in read_role_results(ctx.workspace)] == ["model_calls"] * 3
    assert item.subject == stopped.blocker
    assert item.hint and item.hint in (ctx.workspace.root / "STATUS.md").read_text()


@pytest.mark.parametrize("simulated", [True, False], ids=["simulated", "unknown"])
def test_token_ceiling_command(ws_ctx, simulated):
    from myrmidon.orchestration.conductor import Conductor
    from myrmidon.orchestration.roles import Journal

    ws = ws_ctx.workspace
    if not simulated:
        ws_ctx.backend = None
    ws_ctx.config.session.max_tokens = 0
    journal = Journal(ws.state_dir / "transcripts" / "lead.jsonl")
    conductor = Conductor(ws_ctx, journal=journal, bind=None)
    result = conductor.run("Relax")
    assert result.status == "needs_researcher"
    expected = f"myrmidon workflow --resume --mock --study {ws.root}" if simulated else ""
    item, = result.attention
    assert item.hint == expected
    for message in (conductor._allowance()[1], result.blocker, (ws.root / "STATUS.md").read_text()):
        assert "--resume" not in message.replace(expected, "")
        assert expected in message
    # The journal still holds the original stop. Reopening before a booking cannot
    # establish the run mode from that record.
    assert "`myrmidon workflow --resume`" in journal.events()[-1]["blocker"]
    reopened, = study_card(ws.root, ws.root.parent).attention
    assert not reopened.hint and "--resume" not in reopened.subject
