"""gmx energy's .xvg read into a series per term, and the statistics reduced from them
(analysis/reduce.py)."""

from __future__ import annotations

import re

import numpy as np
from pydantic import Field

from myrmidon.analysis.reduce import SERIES_STATISTICS, reduce
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observable import Extracted, Quantity, Series, Window
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import adapter_with
from myrmidon.text import tail

UNIT_BY_TERM = {
    "temperature": "K",
    "pressure": "bar",
    "density": "kg/m^3",
    "volume": "nm^3",
}


class EnergyTerms(Extracted):
    """Named terms of an energy file over a run: each term's statistics (its drift per ns),
    and the terms the file offers when the ones asked for are not among them."""

    time_span_ps: float | None = None
    available_terms: list[str] = Field(default_factory=list)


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


def energy_statistics(ctx: ToolContext, edr_path: str, wanted: list[str],
                      statistics: tuple[str, ...] = (),
                      window: Window | None = None) -> EnergyTerms:
    """Named energy terms of a run's energy file, with their statistics."""
    stage = ctx.workspace.stage("analysis")
    edr = resolve_in_ws(ctx, edr_path)
    xvg, proc = adapter_with("energy_series").energy_series(ctx, edr, wanted, stage)
    command = list(proc.args)
    if proc.returncode != 0 or not xvg.exists():
        menu = energy_menu(proc.stderr + "\n" + proc.stdout)
        advisory = []
        if menu and "No energy terms selected" in proc.stderr + proc.stdout:
            advisory.append(Finding(
                id="ENERGY_TERM_NOT_IN_EDR",
                message=f"none of {wanted} is a label in this .edr. GROMACS matches its "
                "own spellings (hyphens and dots), not spaced names: 'Total Energy' "
                "selects nothing, 'Total-Energy' does.",
                suggestion="retry with the labels this file offers",
            ))
        return EnergyTerms(
            ok=False,
            summary=f"gmx energy failed (exit {proc.returncode}) — "
            + ("the requested terms are not labels in this .edr, which offers: "
               + ", ".join(menu) if advisory
               else "check that the requested terms exist in this .edr"),
            command=command,
            log_tail=tail(proc.stderr),
            notes=advisory,
            available_terms=menu,
        )
    return series_statistics(ctx, xvg, wanted, command, statistics, window)


def series_statistics(ctx: ToolContext, xvg, wanted: list[str], command: list[str] | None = None,
                      statistics: tuple[str, ...] = (),
                      window: Window | None = None) -> EnergyTerms:
    """The statistics of each term an energy series file holds, the usual ones and those
    asked, over ``window`` of it; ``wanted`` names the terms of a file that states no
    legend. A statistic a term's series cannot give is said, with its reason."""
    statistics = tuple(dict.fromkeys([*SERIES_STATISTICS, *statistics]))
    terms = term_series(xvg.read_text(), wanted)
    if not terms:
        return EnergyTerms(ok=False, summary="no data rows parsed from energy.xvg",
                           command=command)
    quantities, parts, notes = [], [], []
    for name, series in terms.items():
        values, absent = reduce(series, statistics, "ns", window)
        quantities += Quantity.of(name, UNIT_BY_TERM.get(name.lower(), "kJ/mol"), **values)
        parts.append(f"{name}: " + ", ".join(f"{k} {v:.4g}" for k, v in values.items()))
        notes += [Finding(id="STATISTIC_NOT_ESTIMATED", message=f"{name}: no {stat}: {why}")
                  for stat, why in absent.items()]
    time_ps = next(iter(terms.values())).time_ps
    span = float(time_ps[-1] - time_ps[0])
    return EnergyTerms(
        summary=f"Energy terms over {span:.1f} ps (drift per ns) — " + "; ".join(parts),
        command=command,
        artifacts=[ArtifactRef.from_path(xvg, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(xvg),
        frames=len(time_ps),
        quantities=quantities,
        notes=notes,
        time_span_ps=span,
    )
