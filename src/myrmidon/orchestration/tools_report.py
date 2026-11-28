"""The study's decisions and its report: why each choice was made, and the product of a study."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.evidence import Basis, DecisionCategory, StudyDecision, unresolved
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, precheck, tool
from myrmidon.core.validation import Precondition
from myrmidon.orchestration.ledger_view import LedgerView

# --- a decision: why, on the ledger where a wake, a mandate and the report read it -----


class DecisionRecordParams(BaseModel):
    category: DecisionCategory = Field(
        description="modeling (the chemical and structural model, the QM/MM partition), "
        "method (force field, charge model, QM functional, cutoff, coupling, timestep), "
        "protocol (stages, ensembles, lengths, restraints), analysis (discard window, "
        "alignment, atom subset, comparisons), diagnosis (a failure's cause, or one ruled out)")
    subject: str = Field(description="what it is about: a residue, a molecule, a parameter, "
                         "a stage, a window")
    choice: str = Field(description="what was chosen, or ruled out; numbers stay in the "
                        "ledger")
    by: Literal["researcher", "model", "default"] = Field(
        default="model", description="researcher (with their words in said), model, or "
        "default (a named default taken as it stands)")
    said: str = Field(default="", description="the researcher's words, verbatim")
    basis: Basis

    @model_validator(mode="after")
    def _a_decision(self) -> DecisionRecordParams:
        StudyDecision.model_validate(self.model_dump())  # its rules: a researcher's words
        return self


@tool(
    "decision_record",
    description="Record a scientific decision of the study, or a cause ruled out, on its "
    "ledger: its category, subject and choice, who made it and the basis it rests on. A "
    "wake, the mandate's approval and the report read it back.",
    tags={"decision"},
)
def decision_record(ctx: ToolContext, params: DecisionRecordParams) -> Observation:
    from myrmidon.knowledge.methods import knowledge_resolver

    precheck(ctx, unresolved(params.basis, ctx.workspace,
                             knowledge_exists=knowledge_resolver(ctx.protocols)))
    decision = StudyDecision.model_validate(params.model_dump())
    return Observation(ok=True, summary=f"{decision.category} decision on "
                       f"{decision.subject} recorded", result=decision)


# --- the report: the product of a study -----------------------------------------------


class StudyReportParams(BaseModel):
    narrative: dict[str, str] = Field(
        default_factory=dict,
        description="your prose for each section, keyed results (what the deliverables' "
        "numbers mean physically), stages (what the stage checks say), methods, decisions, "
        "deviations, question, record — placed after what the harness writes there (prose "
        "under another name is a section of its own after them). A value of your own that "
        "no section states is not in the study.",
    )
    output: str = Field(default="report.md",
                        description="a file name in the study's directory")
    max_rows: int = Field(default=40, ge=1, description="table rows per section of a fit's tables")


def study_report_gate(ctx: ToolContext, params: StudyReportParams):
    from pathlib import PurePosixPath

    checked = ["inside_the_study"]
    if PurePosixPath(params.output).name != params.output or not params.output.endswith(".md"):
        return [Precondition(
            id="REPORT_OUTPUT_NOT_IN_STUDY",
            message=f"{params.output!r}: the report is a .md file in the study's own directory",
            suggestion="give a file name such as report.md")], checked
    return [], checked


@tool(
    "study_report",
    description="Write the study's report from its trace, with its data as report.json: "
                "question, results (each deliverable, or with no mandate each measurement), "
                "stages and their checks, system and methods, decisions, deviations, record, "
                "a fit's tables. The harness writes every value; you add prose per section.",
    tags={"report"},
    contract=Contract(produces=(Produces("report"),)),
)
def study_report(ctx: ToolContext, params: StudyReportParams) -> Observation:
    precheck(ctx, study_report_gate(ctx, params)[0])
    import json

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import read_mandate
    from myrmidon.orchestration.report import (
        ledger_report,
        mandate_report,
        narrative_sections,
        render_sections,
    )

    mandate = read_mandate(ctx.workspace)
    path = ctx.workspace.root / params.output
    sidecar = path.with_suffix(".json")
    sections, values, record = (mandate_report(ctx, mandate, sidecar.name)
                                if mandate is not None else ledger_report(ctx, sidecar.name))
    text = render_sections(sections, params.narrative)
    fit = _fit_tables(ctx, params)
    path.write_text(text + fit["text"])
    sidecar.write_text(json.dumps(
        {"rounds": [], **fit["data"], **record, "values": [v.model_dump() for v in values]},
        indent=1, sort_keys=True, default=str) + "\n")
    own = list(narrative_sections(params.narrative)[1])
    report, data = ctx.workspace.relpath(path), ctx.workspace.relpath(sidecar)
    return Observation(
        ok=True,
        summary=f"report written to {report}, its data to {data}: {len(values)} parsed "
        f"value(s); file_read path={report} reads it, path={data} its data"
        + (f"; your section(s) {', '.join(own)} follow the report's" if own else "")
        + fit["said"],
        next_call=[{"file_read": {"path": report}}, {"file_read": {"path": data}}],
        path=report,
        artifacts=[ArtifactRef.from_path(path, "report", ctx.workspace.root),
                   ArtifactRef.from_path(sidecar, "report", ctx.workspace.root)],
        values=values,
        rounds=fit["rounds"],
        quiet={"values"},  # every value is in the report written
    )


def _fit_tables(ctx: ToolContext, params: StudyReportParams) -> dict:
    """A study with a fit's collection reports it too: per round the dataset, settings, outcome,
    charge and bonded-term changes, candidate topology and validation, every number re-parsed
    from the files the ledger names, its data for report.json beside them."""
    from myrmidon.orchestration.fit_report import (
        build_fit_report,
        find_rounds,
        fmt_num,
        render_fit_report,
    )

    ws = ctx.workspace
    if not find_rounds(LedgerView.read(ws)):
        return {"text": "", "said": "", "data": {}, "rounds": []}
    data = build_fit_report(ws, compute=ctx.config.compute, backend=ctx.backend)
    digest, bits = [], []
    for r in data["rounds"]:
        terms = sum(len(p.get("unphysical", [])) for p in r["parameters"])
        digest.append({"stage": r["stage"], "clean": r["clean"],
                       "n_snapshots": r["fit"].get("n_snapshots"),
                       "validation_sdf": r["fit"].get("validation_sdf"),
                       "n_unphysical": terms})
        said = (f"{r['stage']}: {r['fit'].get('n_snapshots')} snapshots, SDF "
                f"{fmt_num(r['fit'].get('validation_sdf'))}")
        bits.append(said + (f", {terms} UNPHYSICAL terms" if terms else ""))
    return {"text": "\n\n" + render_fit_report(data, max_rows=params.max_rows),
            "said": f"; {len(digest)} fit round(s) ({'; '.join(bits)})", "rounds": digest,
            "data": data}
