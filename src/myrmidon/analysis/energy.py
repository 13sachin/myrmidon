"""An engine's energy file read into the series of one term (analysis/series.py summarises
it; analysis/observables.py names it). The engine writes the series (its ``energy_series``
capability); this reads the series file it wrote."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from pydantic import Field

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observable import Extracted, Series
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import adapter_with
from myrmidon.text import tail


class EnergyTerms(Extracted):
    """One term of a run's energy file over the run, and the terms the file offers when the
    one asked for is not among them."""

    time_span_ps: float | None = None
    available_terms: list[str] = Field(default_factory=list)
    #: the unit the series file states on its value axis, "" where it states none
    file_unit: str = ""


def parse_xvg(text: str) -> tuple[np.ndarray, list[str]]:
    """Return (data, legends) from xvg text; data col 0 is time."""
    legends: list[str] = []
    rows: list[list[float]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@"):
            m = re.match(r'@\s+s\d+\s+legend\s+"(.+)"', line)
            if m:
                legends.append(m.group(1))
            continue
        rows.append([float(x) for x in line.split()])
    return np.array(rows), legends


def parse_xvg_unit(text: str) -> str:
    """The unit an .xvg states on its value axis: ``@ yaxis label "(kJ/mol)"`` is kJ/mol;
    "" when it states none."""
    found = re.search(r'^@\s+yaxis\s+label\s+"[^"(]*\(([^)]*)\)"', text, re.MULTILINE)
    return found.group(1).strip() if found else ""


def term_series(text: str, wanted: list[str] = ()) -> dict[str, Series]:
    """Each term of an energy series file as a series over its time column: by its legend,
    or by ``wanted`` for a file that states none."""
    data, legends = parse_xvg(text)
    if data.size == 0 or data.ndim != 2 or data.shape[1] < 2:
        return {}
    time_ps = [float(v) for v in data[:, 0]]
    return {name: Series(time_ps=time_ps, values=[float(v) for v in data[:, i]])
            for i, name in enumerate(legends or wanted, start=1) if i < data.shape[1]}


#: one label of gmx energy's selection menu: "  12  Total-Energy   "
_MENU_ENTRY = re.compile(r"(\d+)\s+([^\s\d][^\s]*)")
_MENU_LINE = re.compile(r"^\s*(?:\d+\s+[^\s\d][^\s]*\s*)+$")


def energy_menu(text: str) -> list[str]:
    """The term labels gmx energy printed, in menu order."""
    labels: list[str] = []
    for line in text.splitlines():
        if _MENU_LINE.match(line):
            labels += [label for _n, label in _MENU_ENTRY.findall(line)]
    return labels


def energy_term(ctx: ToolContext, params, term: str) -> EnergyTerms:
    """The series of the term ``term`` (the engine's label) of the run a measuring call
    names: the series file its segments were joined into (``_series``), or its energy file
    (``energy_file``), whose series the engine writes."""
    if params._series:
        return term_found(ctx, ctx.workspace.resolve(params._series), term, None)
    stage = ctx.workspace.stage("analysis")
    source = resolve_in_ws(ctx, params.energy_file)
    xvg, proc = adapter_with("energy_series").energy_series(ctx, source, [term], stage)
    command = list(proc.args)
    if proc.returncode != 0 or not xvg.exists():
        menu = energy_menu(proc.stderr + "\n" + proc.stdout)
        absent = bool(menu) and "No energy terms selected" in proc.stderr + proc.stdout
        return EnergyTerms(
            ok=False, summary=f"the energy file's series could not be written (exit "
            f"{proc.returncode})" + (f": it holds no term {term!r}; it offers: "
                                     + ", ".join(menu) if absent else ""),
            command=command, log_tail=tail(proc.stderr), available_terms=menu,
            notes=[Finding(id="ENERGY_TERM_ABSENT", message=f"the energy file holds no "
                           f"{term!r}: the run did not write it",
                           details={"term": term, "offers": menu})] if absent else [])
    return term_found(ctx, xvg, term, command)


def term_found(ctx: ToolContext, xvg: Path, term: str, command: list[str] | None
               ) -> EnergyTerms:
    """The one term a series file written for ``term`` holds, as its series."""
    text = xvg.read_text()
    found = term_series(text, [term])
    if not found:
        return EnergyTerms(ok=False, summary=f"no data rows in {ctx.workspace.relpath(xvg)}",
                           command=command)
    series = next(iter(found.values()))
    span = series.time_ps[-1] - series.time_ps[0]
    return EnergyTerms(
        summary=f"{term} over {span:.1f} ps, {len(series.values)} values", command=command,
        artifacts=[ArtifactRef.from_path(xvg, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(xvg), frames=len(series.values),
        series={"": series}, time_span_ps=span, file_unit=parse_xvg_unit(text))
