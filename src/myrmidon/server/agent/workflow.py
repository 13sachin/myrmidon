"""Wire the workflow and standalone review to native conversations and transcripts."""

from __future__ import annotations

from pathlib import Path
from threading import Event

from myrmidon.core.tool import ToolContext
from myrmidon.orchestration.conductor import (
    Checkpoint,
    Conductor,
    CriticVerdict,
    WorkflowResult,
    review_request,
    review_verdict,
)
from myrmidon.orchestration.report import review_snapshot
from myrmidon.orchestration.roles import RoleRequest
from myrmidon.server.agent.loop import Episode, NativeRunner
from myrmidon.server.agent.session import RoleModel, build_loop, image_capable
from myrmidon.server.agent.transcript import Transcript, restored_history, tool_activity

LEAD_EPISODE = "lead"


def tokens_used(directory: Path) -> int:
    """The model tokens every session recorded in ``directory`` spent, as its transcripts
    state them: the lead's across every resume, each review, each diagnosis."""
    return sum(_model_tokens(Transcript(path.parent, episode_id=path.stem))
               for path in Path(directory).glob("*.jsonl"))


def _model_tokens(transcript: Transcript) -> int:
    total = 0
    for event in transcript.events():
        if event.get("kind") == "model_call":
            reply = event.get("response") or event.get("held_response") or {}
            usage = reply.get("usage") or {}
            total += (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
    return total


def _tokens_once(transcript: Transcript) -> int:
    """The tokens of every episode ``transcript`` records, each counted once
    (``Episode.new_tokens``): the measure an episode's allowance is held to. A usage
    record that states no such count is taken at its summed prompts and completions."""
    total = latest = 0
    for event in transcript.events():
        if event.get("kind") == "usage":
            latest = event.get("new_tokens",
                               event["prompt_tokens"] + event["completion_tokens"])
        elif event.get("kind") == "episode_end":
            total, latest = total + latest, 0
    return total + latest


def _saved_history(transcript: Transcript) -> list[dict]:
    """The lead's messages as its transcript holds them: every request's history, and the
    answer the last one got (an answer joins the trace only with the request after it)."""
    return restored_history(transcript.events())


def run_critic(model: str, ctx: ToolContext, *, checkpoint: Checkpoint,
               prompt: str = "", completion_fn=None, endpoint=None,
               transcript_dir: Path, max_turns: int = 6, snapshot: dict | None = None,
               images: bool | None = None, token_budget: int | None = None,
               digest: dict | None = None, spend_limit: int | None = None,
               replied: str = "", round: int = 0) -> CriticVerdict:
    """Run a standalone review with a fresh read-only conversation."""
    runner = NativeRunner(build_loop(
        ctx, model, endpoint=endpoint, tool_profile="critic", completion_fn=completion_fn,
        max_turns=max_turns, transcript_dir=transcript_dir,
        **({} if images is None else {"images": images})))
    snapshot = snapshot or review_snapshot(ctx, checkpoint)
    request = review_request(
        ctx, snapshot, prompt=prompt, images=runner.loop.images, model_calls=max_turns,
        session_tokens=runner.loop.token_budget if token_budget is None else token_budget,
        study_tokens=spend_limit, digest=digest, replied=replied, round=round)
    result = runner.run(runner.prepare(request), Event())
    return review_verdict(snapshot, result, len(request.attachments))


class NativeWorkflowResult(WorkflowResult):
    """The command also reports the underlying conversation records."""

    lead_episodes: list[Episode]
    operator_episodes: list[Episode]


class WorkflowRunner(Conductor):
    """Supply a native runner per role and read usage from all recorded model calls."""

    def __init__(self, model: str, ctx: ToolContext, *, transcript_dir: Path,
                 lead_completion_fn=None, critic_completion_fn=None, max_turns: int = 40,
                 endpoint=None, images: bool | None = None, critic_model=None, critic_endpoint=None,
                 operator_model=None, operator_endpoint=None, operator_completion_fn=None,
                 spec: Path | None = None):
        self.lead = RoleModel(model, endpoint)
        self.critic = self.lead.override(critic_model, critic_endpoint)
        self.operator = self.lead.override(operator_model, operator_endpoint)
        self.operator_completion_fn = operator_completion_fn
        self.transcript_dir = Path(transcript_dir)
        self.lead_completion_fn = lead_completion_fn
        self.critic_completion_fn = critic_completion_fn
        super().__init__(ctx, journal=Transcript(self.transcript_dir, episode_id=LEAD_EPISODE),
                         bind=self._bind, start_lead=self._start_lead, max_turns=max_turns,
                         images=image_capable(self.critic.endpoint) if images is None else images,
                         spec=Path(spec) if spec else None)

    def run(self, question: str, *, resume: bool = False, reply: str = "") -> NativeWorkflowResult:
        self.lead_episodes = []
        self.operator_episodes = []
        self.lead_runner = NativeRunner(build_loop(
            self.ctx, self.lead.model, endpoint=self.lead.endpoint,
            completion_fn=self.lead_completion_fn, max_turns=self.max_turns,
            transcript_dir=self.transcript_dir), self.lead_episodes)
        result = super().run(question, resume=resume, reply=reply)
        return NativeWorkflowResult(**vars(result), lead_episodes=self.lead_episodes,
                                    operator_episodes=self.operator_episodes)

    def _start_lead(self, instructions: str, *, fresh: bool) -> None:
        history = _saved_history(self.journal) if not fresh and self.journal.path.exists() else None
        self.lead_runner.start(self.journal, instructions, history=history, fresh=fresh)

    def _bind(self, request: RoleRequest):
        if request.role == "lead":
            runner = self.lead_runner
        elif request.role == "critic":
            runner = NativeRunner(build_loop(
                self.ctx, self.critic.model, endpoint=self.critic.endpoint, tool_profile="critic",
                completion_fn=self.critic_completion_fn, transcript_dir=self.transcript_dir,
                max_turns=request.limits.model_calls, images=self.images))
        else:
            runner = NativeRunner(build_loop(
                self.ctx, self.operator.model, endpoint=self.operator.endpoint,
                completion_fn=self.operator_completion_fn, tool_profile="operator",
                token_budget=request.limits.session_tokens, spend_limit=request.limits.study_tokens,
                max_turns=request.limits.model_calls, assigned_stage=request.assigned_stage,
                assigned_submission=request.assigned_recovery,
                mandate_digest=request.mandate_digest, transcript_dir=self.transcript_dir),
                self.operator_episodes)
            runner.start(Transcript(self.transcript_dir, episode_id=request.assignment_id),
                         request.instructions)
        return runner, runner.prepare(request)

    _activity = staticmethod(tool_activity)

    def _spent(self) -> int:
        return tokens_used(self.transcript_dir)

    def _operator_tokens(self, previous: set[str]) -> int:
        return sum(_tokens_once(Transcript(self.transcript_dir, episode_id=key))
                   for key in previous)

    def _operator_events(self) -> list[str]:
        """The provenance ids of what the workflow's operator sessions did."""
        return [e["provenance_id"] for path in sorted(self.transcript_dir.glob("operator-*.jsonl"))
                for e in Transcript(self.transcript_dir, episode_id=path.stem).events()
                if e.get("provenance_id")]
