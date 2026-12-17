"""An engine's energy file read into the series of one term or pairwise group terms
(analysis/series.py summarises it; analysis/observables.py names it). The engine reads its
own file (its ``energy_series`` capability); the series of a run's segments joined into one
are kept in an engine-neutral table (:func:`write_series_table`)."""

from __future__ import annotations

from collections.abc import Sequence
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
    """One term (or decomposed pair of terms) of a run's energy file over the run, and the
    terms the file offers when the one asked for is not among them."""

    time_span_ps: float | None = None
    available_terms: list[str] = Field(default_factory=list)
    #: the unit the series file states on its value axis, "" where it states none
    file_unit: str = ""
    #: the pair of energy groups read (e.g. "Protein-LIG"), when pairwise
    energy_pair: str = ""
    #: remediation hint when pairwise decomposition is absent or ambiguous
    hint: str = ""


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
    owner = adapter_owning(source)
    held = owner.energy_series(ctx, source, [term], stage)
    if (held.path is None and (spaced := term.replace("-", " ")) != term
            and spaced in held.available_terms):
        held = owner.energy_series(ctx, source, [spaced], stage)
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


def _term(ctx: ToolContext, found: dict[str, Series], unit: str, path: Path, term: str,
          command: list[str] | None, unread: list[Finding]) -> EnergyTerms:
    """The one term ``found`` holds for ``term``, as its series, read from ``path``; the
    rows of the file left unread (``unread``) are noted."""
    series = (found.get(term) or found.get(term.replace("-", " "))
              or next(iter(found.values()), None))
    if series is None or not series.values:
        return EnergyTerms(ok=False, summary=f"no data rows in {ctx.workspace.relpath(path)}",
                           command=command, notes=unread)
    span = series.time_ps[-1] - series.time_ps[0]
    return EnergyTerms(
        summary=f"{term} over {span:.1f} ps, {len(series.values)} values", command=command,
        artifacts=[ArtifactRef.from_path(path, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(path), frames=len(series.values),
        series={"": series}, time_span_ps=span, file_unit=unit, notes=unread)


def _split_pair(pair_key: str, known_groups: set[str]) -> tuple[str, str] | None:
    """Split ``<GroupA>-<GroupB>`` into ``(GroupA, GroupB)``, preserving hyphenated group
    names (such as ``Protein-H``) when self-pair entries identify the group names."""
    for a in sorted(known_groups, key=len, reverse=True):
        prefix = f"{a}-"
        if pair_key.startswith(prefix):
            b = pair_key[len(prefix):]
            if b in known_groups:
                return a, b
    for a in sorted(known_groups, key=len, reverse=True):
        prefix = f"{a}-"
        if pair_key.startswith(prefix) and pair_key[len(prefix):]:
            return a, pair_key[len(prefix):]
        suffix = f"-{a}"
        if pair_key.endswith(suffix) and pair_key[:-len(suffix)]:
            return pair_key[:-len(suffix)], a
    left, sep, right = pair_key.partition("-")
    return (left, right) if sep and left and right else None


def _cross_pairs(offers: Sequence[str], coul_prefix: str, lj_prefix: str
                 ) -> tuple[dict[str, str], dict[str, str], list[tuple[str, str, str]]]:
    """Discover pairwise short-range Coulomb and Lennard-Jones terms in ``offers`` and
    return ``(coul_by_pair, lj_by_pair, [(pair_key, group_a, group_b), ...])`` for distinct
    cross-group pairs ``group_a != group_b``."""
    coul = {t[len(coul_prefix):]: t for t in offers if t.startswith(coul_prefix)}
    lj = {t[len(lj_prefix):]: t for t in offers if t.startswith(lj_prefix)}
    keys = [k for k in coul if k in lj]
    known: set[str] = set()
    for k in keys:
        mid = len(k) // 2
        if len(k) % 2 == 1 and k[mid] == "-" and k[:mid] == k[mid + 1:]:
            known.add(k[:mid])
    cross: list[tuple[str, str, str]] = []
    for k in keys:
        split = _split_pair(k, known)
        if split is not None and split[0] != split[1]:
            cross.append((k, split[0], split[1]))
    return coul, lj, cross


def _wanted_groups(params) -> tuple[str, str]:
    obs = getattr(params, "_observable", None)
    want_a = getattr(params, "target", None) or getattr(obs, "target", None) or ""
    want_b = (getattr(params, "reference_subsystem", None)
              or getattr(obs, "reference", None) or "")
    return str(want_a).strip(), str(want_b).strip()


def _matches_group(group: str, wanted: str) -> bool:
    g, w = group.strip().lower(), wanted.strip().lower()
    return bool(g and w) and g == w


def _select_pair(cross: list[tuple[str, str, str]], want_a: str, want_b: str,
                 remainder: str, offers: list[str], rel_source: str,
                 coul_prefix: str, lj_prefix: str, whole_system: Sequence[str],
                 pair_hint: str) -> tuple[str, str, str] | EnergyTerms:
    """Pick one ``(pair_key, group_a, group_b)`` or return a structured failure."""
    if not cross:
        present_whole = [t for t in whole_system if t in offers]
        whole_clause = (f" (only whole-system {', '.join(present_whole)} present)"
                        if present_whole else "")
        msg = (f"no pairwise short-range energy-group terms ({coul_prefix}<A>-<B> and "
               f"{lj_prefix}<A>-<B>) in {rel_source}{whole_clause}; {pair_hint}")
        return EnergyTerms(
            ok=False, code="ENERGY_GROUPS_ABSENT", summary=msg, hint=pair_hint,
            available_terms=offers,
            notes=[Finding(id="ENERGY_GROUPS_ABSENT", message=msg, suggestion=pair_hint,
                           details={"available_terms": offers,
                                    "whole_system_terms": present_whole})])
    rem = remainder.lower()
    if want_a and want_b:
        matched = [p for p in cross
                   if (_matches_group(p[1], want_a) and _matches_group(p[2], want_b))
                   or (_matches_group(p[1], want_b) and _matches_group(p[2], want_a))]
        if not matched:
            pairs = [p[0] for p in cross]
            hint = f"choose from available energy-group pairs: {', '.join(pairs)}"
            msg = (f"no short-range energy pair matching {want_a!r} and {want_b!r} in "
                   f"{rel_source}; available pairs: {', '.join(pairs)}")
            return EnergyTerms(
                ok=False, code="ENERGY_PAIR_ABSENT", summary=msg, hint=hint,
                available_terms=offers,
                notes=[Finding(id="ENERGY_PAIR_ABSENT", message=msg, suggestion=hint,
                               details={"target": want_a, "reference": want_b,
                                        "available_pairs": pairs})])
    elif want_a or want_b:
        wanted = want_a or want_b
        pool = [p for p in cross
                if _matches_group(p[1], wanted) or _matches_group(p[2], wanted)]
        if not pool:
            pairs = [p[0] for p in cross]
            hint = f"choose from available energy-group pairs: {', '.join(pairs)}"
            msg = (f"no short-range energy pair involving {wanted!r} in {rel_source}; "
                   f"available pairs: {', '.join(pairs)}")
            return EnergyTerms(
                ok=False, code="ENERGY_PAIR_ABSENT", summary=msg, hint=hint,
                available_terms=offers,
                notes=[Finding(id="ENERGY_PAIR_ABSENT", message=msg, suggestion=hint,
                               details={"wanted": wanted, "available_pairs": pairs})])
        explicit = [p for p in pool if not rem or rem not in (p[1].lower(), p[2].lower())]
        matched = explicit or pool
    else:
        explicit = [p for p in cross if not rem or rem not in (p[1].lower(), p[2].lower())]
        matched = explicit or cross

    if len(matched) > 1:
        pairs = [p[0] for p in matched]
        hint = ("pass target and reference_subsystem matching the desired energy groups "
                f"({', '.join(pairs)})")
        msg = (f"multiple explicit short-range energy-group pairs in {rel_source} "
               f"({', '.join(pairs)}); {hint}")
        return EnergyTerms(
            ok=False, code="ENERGY_PAIR_AMBIGUOUS", summary=msg, hint=hint,
            available_terms=offers,
            notes=[Finding(id="ENERGY_PAIR_AMBIGUOUS", message=msg, suggestion=hint,
                           details={"available_pairs": pairs})])
    return matched[0]


def _pack_pair_series(ctx: ToolContext, component: str, pair_key: str,
                      coul: Series | None, lj: Series | None, unit: str, path: Path,
                      command: list[str] | None, notes: list[Finding]) -> EnergyTerms:
    """Assemble ``coulomb_sr``, ``lj_sr``, or summed ``interaction_energy`` series."""
    rel = ctx.workspace.relpath(path)
    if component == "coulomb_sr":
        if coul is None or not coul.values:
            return EnergyTerms(ok=False, summary=f"no Coulomb short-range rows in {rel}",
                               command=command, notes=notes)
        span = coul.time_ps[-1] - coul.time_ps[0]
        return EnergyTerms(
            summary=f"{pair_key} short-range Coulomb over {span:.1f} ps, "
                    f"{len(coul.values)} values",
            command=command, energy_pair=pair_key,
            artifacts=[ArtifactRef.from_path(path, "data", root=ctx.workspace.root)],
            series_file=rel, frames=len(coul.values), series={"": coul},
            time_span_ps=span, file_unit=unit, notes=notes)
    if component == "lj_sr":
        if lj is None or not lj.values:
            return EnergyTerms(ok=False, summary=f"no Lennard-Jones short-range rows in {rel}",
                               command=command, notes=notes)
        span = lj.time_ps[-1] - lj.time_ps[0]
        return EnergyTerms(
            summary=f"{pair_key} short-range Lennard-Jones over {span:.1f} ps, "
                    f"{len(lj.values)} values",
            command=command, energy_pair=pair_key,
            artifacts=[ArtifactRef.from_path(path, "data", root=ctx.workspace.root)],
            series_file=rel, frames=len(lj.values), series={"": lj},
            time_span_ps=span, file_unit=unit, notes=notes)
    if coul is None or lj is None or not coul.values or len(coul.values) != len(lj.values):
        return EnergyTerms(
            ok=False, summary=f"incomplete pairwise short-range series in {rel}",
            command=command, notes=notes)
    total = Series(time_ps=list(coul.time_ps),
                   values=[float(c + v) for c, v in zip(coul.values, lj.values, strict=True)])
    span = total.time_ps[-1] - total.time_ps[0]
    return EnergyTerms(
        summary=f"{pair_key} short-range interaction energy over {span:.1f} ps, "
                f"{len(total.values)} values",
        command=command, energy_pair=pair_key,
        artifacts=[ArtifactRef.from_path(path, "data", root=ctx.workspace.root)],
        series_file=rel, frames=len(total.values),
        series={"interaction_energy": total, "coulomb_sr": coul, "lj_sr": lj},
        time_span_ps=span, file_unit=unit, notes=notes)


def pair_energy_terms(ctx: ToolContext, params, *, component: str,
                      prefixes: tuple[str, str], whole_system: Sequence[str] = (),
                      remainder: str = "", pair_hint: str = "") -> EnergyTerms:
    """Decompose short-range pairwise nonbonded interaction energies between two energy
    groups from an engine energy file (``coulomb_sr``, ``lj_sr``, and their sum
    ``interaction_energy``)."""
    coul_prefix, lj_prefix = prefixes
    want_a, want_b = _wanted_groups(params)
    if params._series:
        path = ctx.workspace.resolve(params._series)
        found, unit = read_series_table(path)
        if "coulomb_sr" in found or "lj_sr" in found:
            return _pack_pair_series(ctx, component, "joined", found.get("coulomb_sr"),
                                     found.get("lj_sr"), unit, path, None, [])
        offers = list(found)
        coul_map, lj_map, cross = _cross_pairs(offers, coul_prefix, lj_prefix)
        picked = _select_pair(cross, want_a, want_b, remainder, offers,
                              ctx.workspace.relpath(path), coul_prefix, lj_prefix,
                              whole_system, pair_hint)
        if isinstance(picked, EnergyTerms):
            return picked
        pair_key = picked[0]
        return _pack_pair_series(ctx, component, pair_key, found.get(coul_map[pair_key]),
                                 found.get(lj_map[pair_key]), unit, path, None, [])

    stage = ctx.workspace.stage("analysis")
    source = resolve_in_ws(ctx, params.energy_file)
    rel_source = ctx.workspace.relpath(source)
    owner = adapter_owning(source)
    terms_reading = owner.energy_terms(ctx, source)
    offers = list(terms_reading.value or [])
    if not offers:
        return EnergyTerms(
            ok=False, code="MEASURE_ENERGY_FAILED",
            summary=f"could not list energy terms in {rel_source}",
            notes=terms_reading.findings(rel_source))

    coul_map, lj_map, cross = _cross_pairs(offers, coul_prefix, lj_prefix)
    picked = _select_pair(cross, want_a, want_b, remainder, offers, rel_source,
                          coul_prefix, lj_prefix, whole_system, pair_hint)
    if isinstance(picked, EnergyTerms):
        return picked
    pair_key = picked[0]
    coul_term, lj_term = coul_map[pair_key], lj_map[pair_key]
    needed = ([coul_term] if component == "coulomb_sr"
              else [lj_term] if component == "lj_sr"
              else [coul_term, lj_term])
    held = owner.energy_series(ctx, source, needed, stage)
    proc, command = held.proc, list(held.proc.args)
    if held.path is None:
        return EnergyTerms(
            ok=False, summary=f"pairwise energy series could not be written (exit "
            f"{proc.returncode})", command=command, log_tail=tail(proc.stderr),
            available_terms=held.available_terms or offers)
    unread = [u.finding(ctx.workspace.relpath(held.path)) for u in held.unread]
    return _pack_pair_series(
        ctx, component, pair_key, held.series.get(coul_term), held.series.get(lj_term),
        held.unit, held.path, command, unread)
