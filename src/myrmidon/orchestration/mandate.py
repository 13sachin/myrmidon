"""A study's mandate written for the researcher to approve, and shown: the library behind
mandate_write and mandate_show.

The mandate (core/mandate.py) is what the researcher bounds the protocol
(orchestration/protocol.py) by — the question, the pinned system, their locks and the
ceiling. There is no approve tool: a `ready` return is the signal. The model tells the
researcher the stages and their cost in core-hours and ends its turn; the researcher
approves with `/approve` in Hermes, the dialog in Pi, or `myrmidon approve` at a terminal
(core/mandate.py records it).
"""

from __future__ import annotations

import json
import shlex
from difflib import get_close_matches

from pydantic import BaseModel, Field

from myrmidon.config import backend_choices
from myrmidon.core import mandate as mandates
from myrmidon.core import simulation
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import study_decisions
from myrmidon.core.observation import Observation, ToolError, failed, refused
from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import REGISTRY, ToolContext, books, recorded
from myrmidon.core.validation import Finding
from myrmidon.core.workspace import PROTOCOL_FILE
from myrmidon.engines.registry import compiled_seed
from myrmidon.execution.jobs import Spend, spent_under_mandates
from myrmidon.execution.qm_region import open_chemistry, region_charges
from myrmidon.orchestration.protocol import (
    APPROVAL_FORMS,
    compiled,
    incoherent,
    unsupported_scan,
)

CEILING_QUESTION = "How many core-hours may this study book at most?"
SYSTEM_QUESTION = "Which files are the system to simulate?"


class MandateStatement(BaseModel):
    """A mandate as a call states it: the fields it sets (``model_fields_set``), a stated None
    included; on a revision, each other field is the revised mandate's. ``system_files``
    are pinned besides the protocol's system files."""

    question: str | None = Field(default=None, description="the researcher's question, "
                                 "verbatim; a revision keeps the revised mandate's")
    ceiling_core_h: float | None = Field(default=None, description="the most the researcher "
                                         "lets the study book, in core-hours")
    locks: list[mandates.LockRule] | None = Field(
        default=None, description="what the researcher decided that the protocol must keep: "
        "their words, and the protocol fields it fixes by path")
    system_files: list[str] = Field(default_factory=list, description="files the approval "
                                    "pins besides the protocol's system files")
    reruns: int | None = Field(default=None, ge=0, description="identical reruns of a failed "
                               "job the harness may make on its own (default 1)")
    model_fixes: int | None = Field(default=None, ge=0, description="changes outside the "
                                    "researcher's locks the model may make on its own after a "
                                    "failure (default 2)")
    deadline_h: float | None = Field(default=None, description="hours after which the "
                                     "harness stops and asks")
    watch: mandates.WatchTerms | None = Field(
        default=None, description="Running-job terms bound by the approval digest. Unset "
        "keeps the terms already written, or the default terms the mandate shows. A supplied "
        "object replaces the terms. Use {} or null to turn all terms off.")
    questions: list[str] = Field(default_factory=list, max_length=mandates.MAX_QUESTIONS,
                                 description="what only the researcher can still answer; the "
                                 "mandate waits on them")
    revise: bool = Field(default=False, description="replace an approved mandate with a new "
                         "revision, which the researcher approves again; every field the "
                         "call leaves out but questions and reason is the revised mandate's")
    reason: str = Field(default="", description="why the approved mandate is revised")


def unread_targets(ctx: ToolContext, decisions: list[mandates.LockRule],
                   stages: list[simulation.Stage] | None = None) -> list[Finding]:
    """A lock whose target names no input set, no stage of the protocol (read as the
    templates the stage is told with), no tool that books, no backend and is
    not ``*``, or a key nothing on its target reads — the tool's or the booking's
    parameters, the engine keys of the set's engine, any of these for ``*`` — is checked
    against nothing at submission: the researcher would approve a lock that holds nothing."""
    from myrmidon.execution.backend import Resources
    from myrmidon.knowledge.catalog import engines, for_engine, installed_version
    from myrmidon.knowledge.inputsets import rendering_engine
    from myrmidon.knowledge.methods import TemplateStore, running_adapter, templates_for

    booking = {spec.name: spec for spec in REGISTRY.specs() if books(spec)}
    backends = {*backend_choices(), str(getattr(ctx.config, "backend", ""))}
    known = {"*", *backends, *booking}
    # a finding a researcher's decision accepts: its keys are the evidence it is bound to
    from myrmidon.engines.registry import adapters

    decided = {check.id for owner in adapters() for check in owner.checks if check.decided}
    known |= decided
    sets = {s.id: s for s in ctx.inputsets.all()} if ctx.inputsets is not None else {}
    # a template a stage is told with renders files the gate reads by its id, as a purpose
    # set's are; one only extended (kinds: []) is never what a render cites
    sets |= {t.id: t for t in TemplateStore.default().all() if t.kinds and t.id not in sets}
    known |= set(sets)
    # a stage of the method stands for the templates it is told with
    told = {stage.name: [t.id for t in templates_for(stage.model_dump(mode="json"),
                                                     TemplateStore.default())]
            for stage in stages or [] if stage.name not in known}
    known |= set(told)
    # a compiled seed's decks are read by the engines whose run inputs they are
    compiled = {s.name: running_adapter(s).name for s in stages or []
                if compiled_seed(s) and running_adapter(s) is not None}
    catalogs = {}
    for engine in engines():
        try:
            catalogs[engine] = for_engine(ctx.engines or {}, engine)
        except Exception:  # noqa: BLE001 — an engine with no shipped catalog reads nothing
            continue

    def known_to(catalog, key: str) -> bool:  # an unverified key is the engine's to read
        return catalog.reads(key, written=True, installed=installed_version(
            ctx.engines, catalog.engine)) != "unknown"

    def read_on(target: str, key: str) -> bool:
        if target in decided:
            return True
        if target in compiled:
            catalog = catalogs.get(compiled[target])
            return catalog is not None and known_to(catalog, key)
        if target in told:
            return any(read_on(template, key) for template in told[target])
        if target in booking:
            return key in booking[target].params_model.model_fields
        if target in backends:
            return key in Resources.model_fields
        if target in sets:
            inputset = sets[target]
            # the gate reads a rendered file by the purpose set it came from: a method set
            # and a set that renders nothing are read by nothing at submission
            if getattr(inputset, "axis", None) == "method" or inputset.renders == "none":
                return False
            catalog = catalogs.get(inputset.engine
                                   or rendering_engine(inputset.renders) or "")
            return key in inputset.parameters or (
                catalog is not None and known_to(catalog, key))
        return (any(read_on(t, key) for t in (*booking, *backends))
                or any(known_to(c, key) for c in catalogs.values()))

    def readable(target: str) -> list[str]:
        """The keys a target reads, for the nearest-spelling suggestion."""
        if target in compiled:
            catalog = catalogs.get(compiled[target])
            return list(catalog.keys) if catalog is not None else []
        if target in told:
            return [key for template in told[target] for key in readable(template)]
        if target in booking:
            return list(booking[target].params_model.model_fields)
        if target in backends:
            return list(Resources.model_fields)
        if target in sets:
            inputset = sets[target]
            catalog = catalogs.get(inputset.engine
                                   or rendering_engine(inputset.renders) or "")
            return [*inputset.parameters, *(catalog.keys if catalog is not None else [])]
        return []

    out = []
    for d in decisions:
        target, suffix, _ = d.target.partition("@")
        if suffix and target in backends:
            out.append(f"the lock \"{d.said}\" has a version suffix on a backend target. "
                       f"Use {target!r} as the target.")
            continue
        if target not in known:
            out.append(f"the lock \"{d.said}\" targets {d.target!r}, which no submission "
                       "reads: name a stage of the protocol, a template a stage is told with "
                       "(not one only extended) or an input set id, a tool that books a job, "
                       "the backend, "
                       "or *. A choice the system files, the ceiling or the approval already "
                       "hold keeps its words with no keys")
            continue
        unread = sorted(k for k in d.keys if not read_on(target, k))
        if not unread:
            continue
        inputset = sets.get(target)
        if inputset is not None and getattr(inputset, "axis", None) == "method":
            why = "a method set's values are read through the purpose set rendered with it: " \
                  "lock them on that purpose set"
        elif inputset is not None and inputset.renders == "none":
            why = f"{target} renders no file: lock the values on the tool that takes them"
        else:
            near = [] if target == "*" else sorted({m for k in unread for m in
                                                     get_close_matches(k, readable(target),
                                                                       n=3, cutoff=0.6)})
            why = f"{target} reads no such key" + (
                f" (nearest it reads: {', '.join(near)})" if near else "")
        out.append(f"the lock \"{d.said}\" locks {', '.join(unread)} on {target}: "
                   f"{why}. A choice the system files, the ceiling or the approval already "
                   "hold keeps its words with no keys")
    return [Finding(id="MANDATE_TARGET_UNREAD", message=m)
            for m in out]


def _spent(ctx: ToolContext) -> Spend:
    ws = ctx.workspace
    return spent_under_mandates(ws, mandates.approved_digests(ws), ctx.backend,
                                ctx.config.compute)


#: what a lock may name that no stage holds, and what holds it instead
HELD_ELSEWHERE = {"ceiling_core_h": "ceiling_core_h, which the researcher approves,",
                  "cost": "ceiling_core_h, which the researcher approves,",
                  "subsystems": "the system's manifest", "selections": "the system's "
                  "selections", "system": "the system",
                  "hamiltonian": "the system's Hamiltonian",
                  "deliverables": "the observables", "observables": "the observables"}


def _held_elsewhere_dropped(spec: simulation.SimulationSpec, locks: list) -> list[str]:
    """Drops each lock on a field outside the protocol's stages (a path whose head is no
    stage's name), keeping the researcher's words, and says so: the approval or the system
    already holds what it names."""
    stages = {s.name for s in spec.stages}
    said = []
    for rule in locks:
        for path in list(rule.locks):
            head = path.split(".")[0]
            held = HELD_ELSEWHERE.get(head) if head not in stages else None
            if held:
                del rule.locks[path]
                said.append(f"\"{rule.said}\": its lock on {path} is dropped, since "
                            f"{held} holds it; the lock stands as its words")
    return said


def _unread_dropped(spec: simulation.SimulationSpec, locks: list) -> list[str]:
    """Drops each lock, or item of a locked mapping, that nothing the stages compile to
    reads, keeping the researcher's words, and says so. Run once the locks are known to agree
    with the stages: a lock that contradicts its stage is refused, never dropped."""
    from myrmidon.execution.stage import unread_locks
    from myrmidon.knowledge.methods import TemplateStore

    said = []
    for at, path, item, _ in unread_locks(spec, locks, TemplateStore.default()):
        on, _ = simulation.lock_path(path)
        if any(compiled_seed(s) and (on == "*" or s.name == on)
               for s in spec.stages):
            continue
        rule = locks[at]
        held = rule.locks.get(path)
        if item is not None and isinstance(held, dict):
            held.pop(item, None)
            if held:
                said.append(f"\"{rule.said}\": its lock on {path}.{item} is dropped, "
                            "since nothing the stages compile to reads it; the rest binds")
                continue
        rule.locks.pop(path, None)
        said.append(f"\"{rule.said}\": its lock on {path} is dropped, since nothing the "
                    "stages compile to reads it; the lock stands as its words")
    return said


def _questions(ctx: ToolContext, spec: simulation.SimulationSpec | None, locks: list
               ) -> tuple[list[str], list[Finding]]:
    """What only the researcher can answer of the protocol, and what its region's chemistry
    left unread: a QM region's chemistry its selection leaves open and no lock settles, and a
    coupled stage's charge its atoms do not decide (execution/qm_region.py)."""
    if spec is None:
        return [], []
    chemistry = open_chemistry(ctx.workspace, spec.stages, locks)
    asked, _ = region_charges(ctx, spec.model_copy(deep=True), locks, {})
    return [*chemistry.questions, *asked], list(chemistry.findings)


def _pins_of(ws, spec: simulation.SimulationSpec | None, files: list[str]
             ) -> list[simulation.Pin]:
    """What an approval binds by its bytes: the protocol's system files, each file a stage's
    seed supplies, and the files the call names besides, each once."""
    paths = [*(f.path for f in (spec.system.files if spec else [])),
             *(file.pin.path for stage in (spec.stages if spec else []) if stage.seed
               for file in stage.seed.files if file.pin is not None),
             *(ws.relpath(ws.resolve(f)) for f in files)]
    return [simulation.Pin(path=p, sha256=simulation.file_hash(ws, p) or "")
            for p in dict.fromkeys(paths)]


def open_questions(mandate: mandates.Mandate | None) -> list[str]:
    """The questions a drafted mandate waits on the researcher for, each until the draft's
    reason holds its answer (``answer_command`` writes both there). The ceiling and the
    system files are not among them: a study with no protocol yet owes both, and the
    lead's proposal states them."""
    if mandate is None or mandate.status != "needs_input":
        return []
    return [q for q in mandate.questions if q not in (CEILING_QUESTION, SYSTEM_QUESTION)
            and f"{q} " not in mandate.reason]


def answer_command(ws, mandate: mandates.Mandate) -> str:
    """Revise the draft in place, keeping the terms and any extra system files it pins."""
    args = ["myrmidon call mandate_write", "revise=true"]
    if CEILING_QUESTION in mandate.questions:
        args.append('ceiling_core_h="${CORE_HOURS:-null}"')
    if SYSTEM_QUESTION in mandate.questions:
        args.append('system_files="${SYSTEM_FILES:-[]}"')
    elif mandate.system_pins:
        automatic = {pin.path for pin in _pins_of(ws, read_protocol(ws), [])}
        extra = [pin.path for pin in mandate.system_pins if pin.path not in automatic]
        if extra:
            args.append("system_files=" + shlex.quote(json.dumps(extra)))
    # The CLI accepts repeated JSON lists. Each unset answer contributes its
    # original question. Supplied replies go in the revision's existing reason.
    reason = [shlex.quote(mandate.reason)] if mandate.reason else []
    for index, question in enumerate(mandate.questions, 1):
        if question in (CEILING_QUESTION, SYSTEM_QUESTION):
            continue
        answer = f'"${{ANSWER_{index}:-}}"'
        pending = shlex.quote(json.dumps([question]))
        args.append(f'questions="$(test -n {answer} || printf %s {pending})"')
        label = shlex.quote((" " if reason else "") + question + " ")
        reason.append(f'"$(test -z {answer} || printf %s {label} {answer})"')
    if reason:
        args.append("reason=" + "".join(reason))
    return " ".join(args)


def _protected_preview(ctx, mandate) -> str:
    """Keep the recorded terms and findings visible when a dependency cannot be checked."""
    from myrmidon.core.workspace import LEDGER_FILENAME
    from myrmidon.orchestration.lab import _protected_records

    protected = _protected_records(ctx)
    if not protected:
        return ""
    hidden = {item.source for item in protected}
    lines = [protected[0].subject]
    if mandate is not None and mandates.MANDATE_FILE not in hidden:
        lines.extend([mandate.question, f"Ceiling: {mandate.ceiling_core_h:g} core-h",
                      *mandate.questions])
        if LEDGER_FILENAME not in hidden:
            review = mandates.proposal_review(ctx.workspace, mandate)
            if reason := mandates.review_blocker(review, required=False):
                lines.append(reason)
    return "\n".join(lines)


def _observe(ctx: ToolContext, mandate: mandates.Mandate, summary: str | None = None
             ) -> Observation:
    ws = ctx.workspace
    held = mandates.holding(ws)
    spent = _spent(ctx)
    spec = read_protocol(ws)
    comp = compiled(ctx, spec, mandate.locks)
    approved = held is not None and held.digest == mandate.digest
    decided = [d for _, d in study_decisions(ws.ledger.events())]
    text = mandates.render(mandate, spec, comp=comp, spent=spent, detail=True, decided=decided)
    why = mandates.why_not_holding(ws)
    standing = "approved" if approved else f"not approved: {why}"
    obs = Observation(
        ok=True, summary=summary or (
            f"mandate revision {mandate.revision}, {standing}; {spent.used:g} core-h used, "
            f"{spent.in_flight:g} in flight, of {mandate.ceiling_core_h:g}"),
        path=mandates.MANDATE_FILE, status=mandate.status,
        digest=mandate.digest, revision=mandate.revision, questions=mandate.questions,
        estimate_core_h=comp.estimate_core_h, unpriced=list(comp.unpriced),
        stage_prices={name: p.model_dump() for name, p in comp.prices.items()},
        ceiling_core_h=mandate.ceiling_core_h, spent_core_h=spent.total,
        used_core_h=spent.used, in_flight_core_h=spent.in_flight,
        approved=approved,
        why_not=why,
        watch=mandates.watch_view(mandate),
        watch_defaults=mandate.recovery.watch is None,
        text=text)
    if summary is not None:
        if mandate.status == "ready":
            decision = mandates.view(ws, mandate, comp, spent)
            if decision["blocked"]:
                return obs.presented(summary=decision["preview"])
        return obs
    if protected := _protected_preview(ctx, mandate):
        return Observation(ok=True, summary=protected,
                           recorded_fields={"summary": obs.summary, **obs.model_extra})
    view = mandates.view(ws, mandate, comp, spent, detail=True, pad="  ")
    standing = "approved" if approved else "not approved"
    return obs.presented(
        text=view["text"], summary=f"Mandate revision {mandate.revision} is {standing}. "
        f"{spent.used:g} core-h used, {spent.in_flight:g} in flight, "
        f"of {mandate.ceiling_core_h:g}.\n{view['preview']}")


@recorded("mandate_write")
def write_mandate(ctx: ToolContext, params: MandateStatement) -> Observation:
    """The study's mandate written from a mandate_write call: the question, the ceiling, the
    researcher's locks held to the protocol as it stands, the recovery terms, and the system
    pinned by its bytes; ``ready`` with its digest, or ``needs_input`` with the researcher's
    questions, or the refusal of a lock that holds nothing or breaks the protocol."""
    ws = ctx.workspace
    if (old := mandates.schema_refusal(ws)) is not None:
        return refused([old])
    existing = mandates.read_mandate(ws)
    spec = read_protocol(ws)
    stated = params.model_fields_set
    # a system file stated as an object of the call, by its path
    params = params.model_copy(update={"system_files": [
        f if isinstance(f, str) else f.path for f in params.system_files]})
    if params.revise and existing is not None:
        params = params.model_copy(update={k: v for k, v in {
            "question": existing.question, "ceiling_core_h": existing.ceiling_core_h or None,
            "locks": [rule.model_copy(deep=True) for rule in existing.locks],
            "reruns": existing.recovery.reruns, "model_fixes": existing.recovery.model_fixes,
            "deadline_h": existing.recovery.deadline_h}.items()
            if k not in stated or (k == "question" and not (params.question or "").strip())})
    if not (params.question or "").strip():
        return failed("MANDATE_QUESTION_MISSING", "a mandate states the researcher's "
                      "question, verbatim", "question: the researcher's words")
    missing = [f for f in params.system_files if not ws.resolve(f).is_file()]
    if missing:
        return failed("MANDATE_SYSTEM_FILE_MISSING", "no such system file(s): "
                      + ", ".join(missing), "system_files: files the study holds")
    approved = existing is not None and existing.digest in mandates.approved_digests(ws)
    if approved and not params.revise:
        return failed("MANDATE_CHANGE_NOT_A_REVISION", f"mandate revision {existing.revision} is "
                      "approved; a change to it is a revision, which the researcher approves",
                      "revise=true with the reason")
    if params.revise and approved and not params.reason.strip():
        return failed("MANDATE_REVISION_REASON_MISSING", "a revision says why",
                      "reason: why the approved mandate changes")
    locks = [rule.model_copy(deep=True) for rule in params.locks or []]
    unread = unread_targets(ctx, locks, spec.stages if spec else [])
    if unread:  # a lock that holds nothing is not put to the researcher as one
        return Observation(ok=False, summary="a lock binds nothing as written: "
                           + " ".join(f.message for f in unread), findings=unread,
                           error=ToolError(code="MANDATE_TARGET_UNREAD",
                                           message=unread[0].message,
                                           hint="lock the researcher's words on keys the "
                                           "target reads; a choice the system files, the "
                                           "ceiling or the approval hold is a decision_record; "
                                           "how a number is measured goes in its "
                                           "observable's params"))
    view = spec or simulation.SimulationSpec()
    if (refusal := unsupported_scan(view.stages)) is not None:
        return refusal
    dropped = _held_elsewhere_dropped(view, locks)
    from myrmidon.knowledge.methods import TemplateStore, step_problems

    unbound = [*mandates.lock_findings(view, locks),
               *step_problems(view, locks, TemplateStore.default())]
    if unbound:  # the researcher would approve locks the protocol does not keep
        return incoherent(unbound)
    dropped += _unread_dropped(view, locks)
    comp = compiled(ctx, spec, locks)
    if comp.problems:
        return incoherent(list(comp.problems))
    # the harness's own questions first: the model's cannot crowd them out
    questions = []
    if params.ceiling_core_h is None:
        questions.append(CEILING_QUESTION)
    seeded = spec is not None and any(compiled_seed(s) for s in spec.stages)
    if not params.system_files and not (spec and spec.system.files) and not seeded:
        questions.append(SYSTEM_QUESTION)
    asked, chemistry_findings = _questions(ctx, spec, locks)
    questions += [*asked, *params.questions]
    watch = existing.recovery.watch if existing is not None else None
    if "watch" in stated:
        watch = params.watch or mandates.WatchTerms()
    mandate = mandates.Mandate(
        question=params.question, system_pins=_pins_of(ws, spec, params.system_files),
        locks=locks, ceiling_core_h=params.ceiling_core_h or 0.0,
        recovery=mandates.Recovery(**{k: v for k, v in {
            "reruns": params.reruns, "model_fixes": params.model_fixes,
            "deadline_h": params.deadline_h}.items() if v is not None or k == "deadline_h"},
            watch=watch),
        status="needs_input" if questions else "ready",
        questions=questions[:mandates.MAX_QUESTIONS],
        revision=existing.revision + 1 if approved else
        (existing.revision if existing is not None else 1),
        # a draft revision written again keeps why it exists
        reason=params.reason or (existing.reason if existing is not None and not approved
                                 else ""))
    mandate = mandates.write_mandate(ws, mandate)
    if spec is not None and (ws.root / PROTOCOL_FILE).is_file() \
            and spec.question != mandate.question:
        # the question the study answers, carried where a script and a report read it
        simulation.write_protocol(ws, spec.model_copy(update={"question": mandate.question}))
        synced = True
    else:
        synced = False
    if mandate.status == "needs_input":
        summary = (f"mandate revision {mandate.revision} waits on the researcher: ask them "
                   + " ".join(mandate.questions) + " Then write it again with the answers.")
    else:
        summary = ("ready for the researcher: stages "
                   + ", ".join(s.name for s in (spec.stages if spec else []))
                   + (", measuring " + ", ".join(spec.observables)
                      if spec is not None and spec.observables else "")
                   + f"; estimated {comp.estimate_core_h:g} of "
                   f"the ceiling's {mandate.ceiling_core_h:g} core-h"
                   + (f" ({', '.join(comp.unpriced)} unpriced)" if comp.unpriced else "")
                   + ": " + APPROVAL_FORMS + ".")
        over = mandates.over_ceiling(comp.estimate_core_h, mandate.ceiling_core_h)
        if over:  # the researcher cannot approve it as it stands
            summary = (f"mandate revision {mandate.revision} cannot be approved: {over}. "
                       "Shorten the stages or ask the researcher for a higher ceiling.")
    if dropped:
        summary += " Note: " + " ".join(dropped)
    obs = _observe(ctx, mandate, summary)
    obs.findings = [*chemistry_findings, *(Finding(id="MANDATE_NOTE", message=m)
                                           for m in dropped)]
    # the model wrote it; the researcher reads it rendered, and the approval's receipt, the
    # digest, is theirs: it stays on the record, not in what the model is shown to say
    obs.quiet = {"text", "digest"}
    obs.artifacts = [ArtifactRef.from_path(ws.root / mandates.MANDATE_FILE,
                                           mandates.MANDATE_ROLE, ws.root),
                     *([ArtifactRef.from_path(ws.root / PROTOCOL_FILE, "protocol", ws.root)]
                       if synced else [])]
    return obs



class MandateShowRequest(BaseModel):
    pass


@recorded("mandate_show", navigation=True)
def show_mandate(ctx: ToolContext, params: MandateShowRequest) -> Observation:
    """The study's mandate as the researcher reads it, whether an approval of it holds, and
    what its jobs used and hold in flight against the ceiling."""
    mandate = mandates.read_mandate(ctx.workspace)
    old = mandates.schema_refusal(ctx.workspace)
    if mandate is None:
        return refused([old]) if old is not None else failed(
            "MANDATE_ABSENT", "this study has no mandate", "mandate_write once the system is built")
    obs = _observe(ctx, mandate)
    obs.kind = "observe"
    return obs
