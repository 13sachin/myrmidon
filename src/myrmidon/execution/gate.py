"""The gate every call that books resources passes: where it runs, and what it costs.

The registry applies it to any tool whose params state ``resources()``, judging its
findings with the tool's own checks, so no submitting tool can leave the core-hour check
out. A job runs under the
researcher's approved mandate (core/mandate.py) and within its ceiling, less what the
study's ended jobs under it were billed and its jobs in flight booked, over the protocol as it
stands (core/simulation.py) held to the researcher's locks and the pinned system; outside
one, only a person's own call submits it.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from myrmidon.core import mandate as mandates
from myrmidon.core.lineage import submission_findings
from myrmidon.core.provenance import CALL_MANDATE
from myrmidon.core.simulation import SimulationSpec, locks_on, read_protocol, restraint_key
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition, Theirs
from myrmidon.engines.reading import Reading
from myrmidon.execution.accounting import budget_warnings
from myrmidon.execution.backend import place


def submission_gate(ctx: ToolContext, params, tool: str
                    ) -> tuple[list[Finding], list[str]]:
    """A call whose params allow the session (``SESSION_OK``) and fit its envelope runs
    there and books nothing, once a mandate is approved where its params say it needs one
    (``needs_approval()``); any other is a job, priced, and held to the approved mandate:
    its ceiling, its pinned system (the protocol's system is it, and every input descends
    from it, by the ledger) and the researcher's locks, on the protocol as it stands and on
    the files written for it (core/lineage.py); without a scheduler, also to the cores the
    machine has."""
    resources = params.resources()
    checked = []
    if getattr(type(params), "SESSION_OK", False):
        checked.append("placement")
        placement = place(resources, ctx.config.session,
                          after=bool(getattr(params, "after", None)))
        approval = getattr(params, "needs_approval", None)
        if placement.in_session and callable(approval) and approval() \
                and not CALL_MANDATE.get():
            # it books nothing, yet what it opens is the researcher's to approve first
            return [Theirs(
                id="MANDATE_ABSENT", message="not run: the call runs in the session, yet "
                f"only under an approved mandate, and {mandates.why_not_holding(ctx.workspace)}",
                suggestion="mandate_write with the question and the ceiling; say its cost "
                "and digest and end the turn: the researcher approves it")], [*checked,
                                                                             "mandate"]
        if placement.in_session:
            return [Finding(
                id="RUNS_IN_SESSION",
                message=f"runs in the session and books nothing: {placement.reason}",
            )], checked
    checked.append("compute_budget")
    on_synthetic = _on_synthetic(ctx, params)
    if on_synthetic:
        return on_synthetic, [*checked, "synthetic_inputs"]
    if ctx.config.backend == "local":
        checked.append("machine_fit")
    est, findings = budget_warnings(resources, ctx.config.compute, ctx.config.backend)
    ws = ctx.workspace
    if (old := mandates.schema_refusal(ws)) is not None:
        return [*findings, old], [*checked, "mandate_schema"]
    # the registry found the approved mandate this call is made under, if one holds
    held = mandates.read_mandate(ws) if CALL_MANDATE.get() else None
    if held is not None and held.digest == CALL_MANDATE.get():
        checked += ["mandate_ceiling", "mandate_system", "mandate_decisions"]
        spec = read_protocol(ws)
        return [*_within(ctx, held, est, findings), *protocol_findings(ws, spec, held),
                *submission_findings(
                    ws, spec, held, tool, params.model_dump(mode="json", exclude_none=True),
                    resources.model_dump(mode="json", exclude_none=True), ctx.config.backend,
                    expect=lock_expectations(ctx, spec, held))], checked
    checked.append("mandate")
    return [*(w for w in findings if w.id != "COMPUTE_ESTIMATE"),
            Theirs(
                id="MANDATE_ABSENT",
                message=f"not submitted: the job needs {est:g} core-h, and "
                f"{mandates.why_not_holding(ws)}",
                suggestion="protocol_write the stages, then mandate_write with the question "
                "and the ceiling; say its cost and digest and end the turn: the researcher "
                "approves it")
            ], checked


def _on_synthetic(ctx: ToolContext, params) -> list[Finding]:
    """A job booked for real on what a simulated run invented runs on placeholders: refused
    before it books (a booking that is itself simulated is not)."""
    from myrmidon.core.artifacts import consumed_inputs
    from myrmidon.execution.simulated import SimulatedBackend

    ws = ctx.workspace
    if ctx.backend is None or ctx.backend.name == SimulatedBackend.name or ws is None:
        return []
    read = consumed_inputs(params.model_dump(mode="json", exclude_none=True), ws.root,
                           ws.origin)
    if not ws.ledger.synthetic(read):
        return []
    return [Precondition(
        id="BOOKING_ON_SYNTHETIC_INPUT",
        message="the job reads files a simulated run (--mock) wrote, whose numbers are "
        "invented: a real run on them computes nothing the study can use",
        suggestion="prepare the stage again from the system's own files, or keep "
        "simulating with --mock")]


def protocol_findings(ws, spec: SimulationSpec | None, held: mandates.Mandate) -> list:
    """What of the protocol as it stands now the approved mandate does not hold: a stage
    whose value breaks a lock of the researcher's (``MANDATE_DECISION``), a system file or a
    seed's supplied file whose bytes it does not pin (``MANDATE_SYSTEM``). With no protocol
    to read, every lock on a named stage stops the job: nothing holds it."""
    spec = spec or SimulationSpec()
    return [*(Precondition(id="MANDATE_DECISION", message=why,
                           suggestion="protocol_write the stage as the researcher locked it; "
                           "to change the lock, mandate_write with revise=true and the reason")
              for why in mandates.lock_findings(spec, held.locks)),
            *(Precondition(id="MANDATE_SYSTEM", message=f"{path}: not a file the approved "
                           "mandate pins", suggestion="protocol_write over the pinned system; "
                           "for another, mandate_write with revise=true and the reason")
              for path in mandates.unpinned(ws, spec, held))]


def lock_expectations(ctx: ToolContext, spec: SimulationSpec | None, held: mandates.Mandate):
    """``expect(kind, stage)`` for the submission check: the keys a parameter file of that
    kind must hold for the researcher's locks on that stage, compiled from the protocol over
    the facts its system files hold (execution/stage.py); with no protocol to read, every
    stage's locks as any template of the engine compiles them. None when nothing is
    locked."""
    rules = list(held.locks)
    if not any(d.locks for d in rules):
        return None
    spec = spec or SimulationSpec()
    from myrmidon.engines.registry import rendered_files
    from myrmidon.execution.stage import expected_keys
    from myrmidon.knowledge.inputsets import rendering_engine
    from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for

    reading = protocol_facts(ctx, spec)
    facts = reading.value
    ff = facts.get("forcefield")
    templates, methods = TemplateStore.default(), MethodStore.default()
    hamiltonian = methods_for(spec, methods, ff.value if ff is not None else None)
    engine_of = {kind: rendering_engine(renders)
                 for renders, (kind, _) in rendered_files().items()}

    def expect(kind: str, stage: str | None):
        declared = spec.stage(stage)
        if declared is not None and declared.seed is not None and declared.seed.compiled:
            return {}, [f"a compiled seed's high-level lock {field} is unread: {said}; use an "
                        "explicit engine-key decision where supported" for field, _, said
                        in locks_on(spec, rules, stage)]
        engine = engine_of.get(kind)
        if engine is None:
            return {}, []
        values, notes = expected_keys(spec, rules, stage, engine, templates=templates,
                                      methods=hamiltonian,
                                      facts={**facts, **stage_facts(
                                          ctx, declared, {s.name for s in spec.stages})})
        return values, notes + [f.message for f in reading.findings("system")]
    return expect


def protocol_facts(ctx: ToolContext, spec: SimulationSpec) -> Reading[dict]:
    """The facts the protocol's system files hold: its topology's force field, restraints
    and groups, its index's QM group, its structure's starting state."""
    from myrmidon.engines.facts import data_dir_of, system_facts

    files = {}
    for f in spec.system.files:
        path = ctx.workspace.resolve(f.path)
        if path.is_file():
            files.setdefault(f.kind, path)
    facts = system_facts(files, data_dir_of(ctx.engines))
    facts.value.update(manifest_facts(ctx, spec))
    return facts


def partition_files(ctx: ToolContext, stage, stages: Collection[str] = ()
                    ) -> dict[str, Path]:
    """The files a coupled ``stage``'s QM-region partition wrote, by kind: its own, else those
    of the coupled stage it continues with the same region (which shares that stage's
    partition, as the protocol's ``starts_from`` chain runs back to the one partitioned),
    else the latest made for none of the protocol's ``stages``; never another stage's whose
    region differs.
    What its run input counts first (its QM atoms) is a fact of that stage, not of the
    system; a stage that states no region (a seed) has none."""
    from myrmidon.core.lineage import latest_outputs
    from myrmidon.engines.registry import qm_partitioner

    partitioner = qm_partitioner()
    if (stage is None or stage.regime == "mm" or stage.qm_region is None
            or partitioner is None):
        return {}
    ws = ctx.workspace
    made = {ev.params.get("stage") for ev in ws.ledger.events()
            if ev.tool == partitioner.tool and ev.ok and ev.kind == "call" and ev.outputs}
    spec, owner, seen = read_protocol(ws), stage, {stage.name}
    while spec is not None and owner.name not in made:
        begins = spec.starts_from(owner.name)
        if (begins is None or begins.name in seen or begins.regime == "mm"
                or begins.qm_region != stage.qm_region):
            break
        owner = begins
        seen.add(owner.name)
    wrote = latest_outputs(ws, partitioner.tool, owner.name, stages)
    return {k: path for k in partitioner.kinds if k in wrote
            for path in [ctx.workspace.resolve(wrote[k])] if path.is_file()}


def stage_facts(ctx: ToolContext, stage, stages: Collection[str] = ()) -> dict:
    """The facts of the files a coupled ``stage``'s partition wrote (its QM atoms), among the
    protocol's ``stages``."""
    from myrmidon.engines.facts import data_dir_of, system_facts

    files = partition_files(ctx, stage, stages)
    return system_facts(files, data_dir_of(ctx.engines)).value if files else {}


def manifest_facts(ctx: ToolContext, spec: SimulationSpec) -> dict:
    """What the system's manifest says a stage's render reads: the kinds of its
    components, and for each stage's restraints the switches that hold exactly the atoms
    they ask (or the rows generated for them), else why nothing does."""
    from myrmidon.analysis.selection import SelectionFinding, protocol_manifest, stage_restraints
    from myrmidon.knowledge.catalog import SystemFact
    from myrmidon.knowledge.methods import COMPONENT_KINDS

    manifest = protocol_manifest(ctx, spec)
    if manifest is None or manifest.status != "resolved":
        return {}
    pinned = spec.system.manifest.path if spec.system.manifest else ""
    facts = {COMPONENT_KINDS: SystemFact(
        key=COMPONENT_KINDS, value=" ".join(sorted({c.kind for c in manifest.components})),
        rule="manifest", read=[pinned] if pinned else [], sha256=manifest.digest)}
    parts, unmet = {}, {}
    for stage in spec.stages:
        if not stage.restraints:
            continue
        key = restraint_key(stage.restraints, spec.default_restrained)
        plan = stage_restraints(ctx, spec, stage.restraints, manifest)
        if isinstance(plan, SelectionFinding):
            unmet[key] = plan.message
        elif plan.why:
            unmet[key] = plan.why
        else:
            parts[key] = plan.define
    facts["define"] = SystemFact(key="define", value="", rule="restraint_coverage",
                                 read=[pinned] if pinned else [], sha256=manifest.digest,
                                 parts=parts, unmet=unmet)
    return facts


def _within(ctx: ToolContext, held: mandates.Mandate, est: float, findings: list[Finding]):
    """The price against what the mandate has left: the ceiling less what ended jobs were
    billed and jobs in flight booked. Its ceiling is the researcher's approval of the
    spend, so the machine's approval threshold has no say under it; the machine's hard
    limit and the fit still do."""
    from myrmidon.execution.jobs import spent_under_mandates  # jobs declares this gate

    ws = ctx.workspace
    spent = spent_under_mandates(ws, mandates.approved_digests(ws), ctx.backend,
                                 ctx.config.compute)
    ceiling = held.ceiling_core_h
    left = round(ceiling - spent.total, 3)
    yield from findings
    if est > left:
        yield Theirs(
            id="MANDATE_CEILING",
            message=f"not submitted: the job needs {est:g} core-h and the mandate has "
            f"{left:g} of its {ceiling:g} core-h left ({spent.used:g} used, "
            f"{spent.in_flight:g} in flight)",
            suggestion="say so and end the turn: the researcher raises the ceiling "
            "(mandate_write with revise=true, which they approve) or stops here")
        return
    yield Finding(
        id="MANDATE_WITHIN",
        message=f"{est:g} core-h under mandate revision {held.revision} "
        f"({held.digest[:12]}): {left - est:g} of {ceiling:g} core-h left after it")
