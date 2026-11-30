"""An engine's energy file read into the series of one term (analysis/series.py summarises
it; analysis/observables.py names it). The engine reads its own file (its ``energy_series``
capability); the series of a run's segments joined into one are kept in an engine-neutral
table (:func:`write_series_table`)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observable import Extracted, Series
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import adapter_owning
from myrmidon.text import tail


class EnergyTerms(Extracted):
    """One term of a run's energy file over the run, and the terms the file offers when the
    one asked for is not among them."""

    time_span_ps: float | None = None
    available_terms: list[str] = Field(default_factory=list)
    #: the unit the series file states on its value axis, "" where it states none
    file_unit: str = ""
    #: for quantities that are sums of the file's terms: each one's terms ("" the quantity)
    summed_terms: dict[str, list[str]] = Field(default_factory=dict)


def write_series_table(path: Path, time_ps: list[float], series: dict[str, list[float]],
                       unit: str) -> None:
    """Series over one time axis as a table: ``{"unit", "time_ps", "series": {name: values}}``."""
    path.write_text(json.dumps({"unit": unit, "time_ps": time_ps, "series": series}))


def read_series_table(path: Path) -> tuple[dict[str, Series], str]:
    """The series a table :func:`write_series_table` wrote holds, by name, and their unit."""
    held = json.loads(path.read_text())
    time_ps = [float(t) for t in held.get("time_ps", [])]
    return ({name: Series(time_ps=time_ps, values=[float(v) for v in values])
             for name, values in held.get("series", {}).items()}, str(held.get("unit", "")))


def energy_term(ctx: ToolContext, params, term: str) -> EnergyTerms:
    """The series of the term ``term`` (the engine's label) of the run a measuring call
    names: the table its segments were joined into (``_series``), or its energy file
    (``energy_file``), which the engine reads."""
    if params._series:
        path = ctx.workspace.resolve(params._series)
        found, unit = read_series_table(path)
        return _term(ctx, found, unit, path, term, None, [])
    stage = ctx.workspace.stage("analysis")
    source = resolve_in_ws(ctx, params.energy_file)
    held = adapter_owning(source).energy_series(ctx, source, [term], stage)
    proc, command = held.proc, list(held.proc.args)
    if held.path is None:
        offers = held.available_terms
        return EnergyTerms(
            ok=False, summary=f"the energy file's series could not be written (exit "
            f"{proc.returncode})" + (f": it holds no term {term!r}; it offers: "
                                     + ", ".join(offers) if offers else ""),
            command=command, log_tail=tail(proc.stderr), available_terms=offers,
            notes=[Finding(id="ENERGY_TERM_ABSENT", message=f"the energy file holds no "
                           f"{term!r}: the run did not write it",
                           details={"term": term, "offers": offers})] if offers else [])
    return _term(ctx, held.series, held.unit, held.path, term, command,
                 [u.finding(ctx.workspace.relpath(held.path)) for u in held.unread])


def energy_sums(ctx: ToolContext, params, sums: dict[str, list[str]]) -> EnergyTerms:
    """Each named sum of terms (the engine's labels; "" names the quantity itself) of the
    energy file a measuring call names, as one series: the terms read together by the
    engine, added frame by frame. The file recorded is the one the engine wrote the terms
    into; ``summed_terms`` says which of them each series adds."""
    source = resolve_in_ws(ctx, params.energy_file)
    terms = list(dict.fromkeys(term for held in sums.values() for term in held))
    held = adapter_owning(source).energy_series(ctx, source, terms, ctx.workspace.stage("analysis"))
    command = list(held.proc.args)
    unread = ([u.finding(ctx.workspace.relpath(held.path)) for u in held.unread]
              if held.path is not None else [])
    lacking = [term for term in terms if term not in held.series]
    if held.path is None or lacking:
        return EnergyTerms(ok=False, summary="the energy file's series could not be read "
                           f"(exit {held.proc.returncode})"
                           + (f": no series of {', '.join(lacking)}" if lacking else ""),
                           command=command, log_tail=tail(held.proc.stderr), notes=unread)
    time_ps = held.series[terms[0]].time_ps
    if not time_ps:
        return EnergyTerms(ok=False, summary="no data rows in "
                           f"{ctx.workspace.relpath(held.path)}", command=command, notes=unread)
    series = {name: Series(time_ps=time_ps, values=[
        sum(row) for row in zip(*(held.series[t].values for t in parts), strict=True)])
        for name, parts in sums.items()}
    span = time_ps[-1] - time_ps[0]
    return EnergyTerms(
        summary=f"{len(terms)} terms over {span:.1f} ps, {len(time_ps)} values",
        command=command,
        artifacts=[ArtifactRef.from_path(held.path, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(held.path), frames=len(time_ps), series=series,
        time_span_ps=span, file_unit=held.unit, summed_terms=sums, notes=unread)


def _term(ctx: ToolContext, found: dict[str, Series], unit: str, path: Path, term: str,
          command: list[str] | None, unread: list[Finding]) -> EnergyTerms:
    """The one term ``found`` holds for ``term``, as its series, read from ``path``; the
    rows of the file left unread (``unread``) are noted."""
    series = found.get(term) or next(iter(found.values()), None)
    if series is None or not series.values:
        return EnergyTerms(ok=False, summary=f"no data rows in {ctx.workspace.relpath(path)}",
                           command=command, notes=unread)
    span = series.time_ps[-1] - series.time_ps[0]
    return EnergyTerms(
        summary=f"{term} over {span:.1f} ps, {len(series.values)} values", command=command,
        artifacts=[ArtifactRef.from_path(path, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(path), frames=len(series.values),
        series={"": series}, time_span_ps=span, file_unit=unit, notes=unread)
