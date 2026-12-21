"""Researcher actions at the end of a conducted workflow."""

import json
import shlex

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
    assert read_role_results(ctx.workspace)[-1].reason in item.subject
    assert item.hint and item.hint in (ctx.workspace.root / "STATUS.md").read_text()
