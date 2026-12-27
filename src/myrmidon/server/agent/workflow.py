"""The agents of a workflow, each a model in a harness, and the standalone review."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Protocol, get_args

from myrmidon.config import DEFAULT_HARNESS, RoleSettings
from myrmidon.core.tool import ToolContext
from myrmidon.errors import ConfigError
from myrmidon.knowledge.docs import skill_catalogue, skill_opening
from myrmidon.orchestration.conductor import (
    Checkpoint,
    Conductor,
    CriticVerdict,
    WorkflowResult,
    review_request,
    review_verdict,
)
from myrmidon.orchestration.conductor import (
    _tokens_once as _tokens_once,
)
from myrmidon.orchestration.conductor import (
    tokens_used as tokens_used,
)
from myrmidon.orchestration.report import review_snapshot
from myrmidon.orchestration.roles import Role, RoleRequest, Runner
from myrmidon.server.agent.loop import Episode, NativeRunner
from myrmidon.server.agent.session import RoleModel, build_loop, image_capable
from myrmidon.server.agent.transcript import Transcript, restored_history, tool_activity
from myrmidon.server.tool_session import role_skills

LEAD_EPISODE = "lead"
ROLES = get_args(Role)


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


class RoleAgent(Protocol):
    """How one role of a workflow is run by a harness. Built once per workflow, before any
    model call, from the workflow and the role's name; raises ``ConfigError`` where the
    harness cannot run the role's route."""

    #: this run's conversations where the harness holds them in this process, else empty:
    #: the study's journal alone records what the role did and used
    episodes: list[Episode]
    in_process: bool
    #: the optional role settings the harness reads, of those not every harness reads
    takes: frozenset[str]

    def start(self, instructions: str, *, fresh: bool) -> None:
        """Begin the lead's conversation, or carry on the recorded one."""

    def bind(self, request: RoleRequest) -> tuple[Runner, RoleRequest]:
        """The runner of one assignment and the request with the harness's route in it."""


class NativeAgent:
    """A role in this process: the lead keeps its conversation between the assignments of a
    phase, every review and diagnosis has a new one."""

    in_process = True
    takes = frozenset({"endpoint"})

    def __init__(self, workflow: WorkflowRunner, role: Role):
        self.workflow, self.role = workflow, role
        self.route: RoleModel = getattr(workflow, role)
        self.episodes: list[Episode] = []
        self.runner: NativeRunner | None = None

    def _runner(self, **settings) -> NativeRunner:
        return NativeRunner(build_loop(
            self.workflow.ctx, self.route.model, endpoint=self.route.endpoint,
            completion_fn=self.workflow.completion_fns[self.role],
            transcript_dir=self.workflow.transcript_dir, **settings), self.episodes)

    def start(self, instructions: str, *, fresh: bool) -> None:
        journal, history = self.workflow.journal, None
        if not fresh:
            self.runner = self._runner(
                max_turns=self.workflow.max_turns,
                opening=skill_opening(role_skills(self.workflow.ctx.config, self.role)))
            history = _saved_history(journal) if journal.path.exists() else None
        self.runner.start(journal, instructions, history=history, fresh=fresh)

    def bind(self, request: RoleRequest) -> tuple[Runner, RoleRequest]:
        directory = self.workflow.transcript_dir
        if self.role == "lead":
            runner = self.runner
        elif self.role == "critic":
            runner = self._runner(tool_profile="critic", images=self.workflow.images,
                                  max_turns=request.limits.model_calls)
            runner.start(Transcript(directory), request.instructions)
        else:
            runner = self._runner(
                tool_profile="operator", token_budget=request.limits.session_tokens,
                spend_limit=request.limits.study_tokens, max_turns=request.limits.model_calls,
                assigned_stage=request.assigned_stage,
                assigned_submission=request.assigned_recovery,
                mandate_digest=request.mandate_digest)
            runner.start(Transcript(directory, episode_id=request.assignment_id),
                         request.instructions)
        bound = replace(request, transcript_ref=str(runner.loop.transcript.path))
        return runner, runner.prepare(bound)


class PiAgent:
    """A role in a new confined Pi process per assignment. Only the study journal survives."""

    in_process = False
    takes = frozenset({"endpoint"})

    def __init__(self, workflow: WorkflowRunner, role: Role):
        from myrmidon.server.clients.pi.runner import Pi
        from myrmidon.server.endpoints import DIRECT_PROVIDER, get_endpoint, served_model_id

        route: RoleModel = getattr(workflow, role)
        if not route.endpoint or route.endpoint == DIRECT_PROVIDER:
            raise ConfigError(f"Pi requires a named endpoint for the {role}.")
        pi = Pi(workflow.ctx.config.session.pi_series)
        self.episodes: list[Episode] = []
        self.runner = pi.runner(get_endpoint(route.endpoint))
        self.model = served_model_id(route.model)
        self.info = {"name": "pi", "version": pi.version, "endpoint": route.endpoint}

    def start(self, instructions: str, *, fresh: bool) -> None:
        """Each assignment carries its own instructions and handoff."""

    def bind(self, request: RoleRequest) -> tuple[Runner, RoleRequest]:
        return self.runner, replace(request, model_route=self.model, runner_info=self.info)


class CodexAgent:
    """A role in a new confined Codex process per assignment, on the person's ChatGPT
    subscription, which no endpoint serves. Only the study journal survives."""

    in_process = False
    takes = frozenset({"effort"})

    def __init__(self, workflow: WorkflowRunner, role: Role):
        from myrmidon.server.clients.codex.runner import Codex

        held = workflow.ctx.config.roles.get(role)
        self.episodes: list[Episode] = []
        self.runner = Codex(getattr(workflow, role).model,
                            **({"effort": held.effort} if held and held.effort else {}))
        self.info = {"name": "codex", "version": self.runner.version,
                     "effort": self.runner.effort}

    def start(self, instructions: str, *, fresh: bool) -> None:
        """Each assignment carries its own instructions and handoff."""

    def bind(self, request: RoleRequest) -> tuple[Runner, RoleRequest]:
        return self.runner, replace(request, model_route=self.runner.model,
                                    runner_info=self.info)


#: the harnesses a role's settings may name, each by what runs a role in it
HARNESSES: dict[str, Callable[[WorkflowRunner, Role], RoleAgent]] = {
    DEFAULT_HARNESS: NativeAgent, "pi": PiAgent, "codex": CodexAgent}


def check_harness(name: str) -> str:
    if name not in HARNESSES:
        raise ConfigError(f"unknown harness {name!r}: choose from {', '.join(HARNESSES)}")
    return name


def check_taken(role: str, harness: str, **given: str | None) -> None:
    """Refuse a setting the role's harness does not read, rather than leave it unused."""
    for key, value in given.items():
        if value and key not in HARNESSES[harness].takes:
            readers = [name for name, agent in HARNESSES.items() if key in agent.takes]
            raise ConfigError(f"the {role}'s harness, {harness}, takes no {key} "
                              f"({key} = {value!r}): set {key} only for {', '.join(readers)}")


def check_roles(settings: dict[str, RoleSettings], runner: str = "") -> None:
    """Refuse settings that name a role, a harness or a skill there is not, or a setting
    the role's harness (``runner`` where given) does not read. An endpoint's name is
    checked where it is resolved."""
    skills = [name for name, _ in skill_catalogue()]
    for role, held in settings.items():
        if role not in ROLES:
            raise ConfigError(f"unknown role {role!r} in [roles]: choose from {', '.join(ROLES)}")
        try:
            harness = runner or check_harness(held.harness)
            check_taken(role, harness, endpoint=held.endpoint, effort=held.effort)
        except ConfigError as exc:
            raise ConfigError(f"[roles.{role}] {exc}") from None
        if unknown := [name for name in held.skills or [] if name not in skills]:
            raise ConfigError(f"[roles.{role}] unknown skill {', '.join(map(repr, unknown))}: "
                              f"choose from {', '.join(skills)}")


class WorkflowRunner(Conductor):
    """Conduct a study with an agent per role, each the model and the harness named for it."""

    def __init__(self, model: str, ctx: ToolContext, *, transcript_dir: Path,
                 lead_completion_fn=None, critic_completion_fn=None, max_turns: int | None = None,
                 endpoint=None, images: bool | None = None, critic_model=None, critic_endpoint=None,
                 operator_model=None, operator_endpoint=None, operator_completion_fn=None,
                 spec: Path | None = None, harnesses: dict[str, str] | None = None):
        self.lead = RoleModel(model, endpoint)
        self.critic = self.lead.override(critic_model, critic_endpoint)
        self.operator = self.lead.override(operator_model, operator_endpoint)
        self.transcript_dir = Path(transcript_dir)
        self.completion_fns = {"lead": lead_completion_fn, "critic": critic_completion_fn,
                               "operator": operator_completion_fn}
        super().__init__(ctx, journal=Transcript(self.transcript_dir, episode_id=LEAD_EPISODE),
                         bind=lambda request: self.agents[request.role].bind(request),
                         start_lead=lambda *args, **kwargs: self.agents["lead"].start(
                             *args, **kwargs), max_turns=max_turns,
                         images=image_capable(self.critic.endpoint) if images is None else images,
                         spec=Path(spec) if spec else None)
        named = harnesses or {}
        self.agents: dict[str, RoleAgent] = {
            role: HARNESSES[check_harness(named.get(role, DEFAULT_HARNESS))](self, role)
            for role in ROLES}

    def run(self, question: str, *, resume: bool = False, reply: str = "") -> NativeWorkflowResult:
        for agent in self.agents.values():
            agent.episodes.clear()
        result = super().run(question, resume=resume, reply=reply)
        return NativeWorkflowResult(**vars(result),
                                    lead_episodes=list(self.agents["lead"].episodes),
                                    operator_episodes=list(self.agents["operator"].episodes))

    def _activity(self, events: list[dict]) -> list[dict]:
        """A conversation held in this process records its calls in the transcript; of any
        other, the ledger holds them."""
        return tool_activity(events) if self.agents["lead"].in_process else super()._activity(
            events)

    def _operator_events(self) -> list[str]:
        """The provenance ids of what the workflow's operator sessions did."""
        held = [e["provenance_id"] for path in sorted(self.transcript_dir.glob("operator-*.jsonl"))
                for e in Transcript(self.transcript_dir, episode_id=path.stem).events()
                if e.get("provenance_id")]
        return list(dict.fromkeys([*held, *super()._operator_events()]))
