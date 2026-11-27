"""A region's CPMD species, resolved from the QM choices against the indexed library.

Every element of the region and of its boundary caps gets one file and the LMAX/LOC CPMD runs
it with, or a refusal before any spend. MiMiCPy's prepqm silently writes
``{El}_MT_BLYP.psp`` with ``LMAX=S`` for an element its table lacks, so no element is left to
it. A numeric potential offers one channel per column and runs ``LMAX + 1`` of them
(``recpnew_utils.mod.F90:331-366``); a Goedecker potential's own header sets its LMAX
(``:286-330``).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.pp_checks import hardness, xc_check
from myrmidon.engines.mimic.pp_library import PPIndex, PPRecord, index_library, lval, name_variants
from myrmidon.engines.qm import QMChoices, SpeciesPlan, SpeciesRow
from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS

_SOURCE = "https://gitlab.com/mimic-project/cpmd/-/blob/72922c3/src/recpnew_utils.mod.F90"
_NAME_BYTES = 40  # CPMD's species filename field
Role = Literal["core", "boundary"]


class _Plan:
    def __init__(self, library: str | None):
        self.library = library
        self.rows: list[SpeciesRow] = []
        self.refusals: list[Finding] = []
        self.findings: list[Finding] = []
        #: whether the element in hand is one a region holds; a choice no region uses is
        #: said, never refused
        self.required = True

    def refuse(self, code: str, message: str, suggestion: str, **details) -> None:
        if not self.required:
            self.findings.append(Finding(
                id="QM_PP_UNUSED_CHOICE_UNAVAILABLE",
                message=message + "; no region holds this element, so nothing runs with it",
                suggestion=suggestion, sources=[_SOURCE], details={**details, "code": code}))
            return
        self.refusals.append(Precondition(id=code, message=message, suggestion=suggestion,
                                          needs=["hamiltonian.qm"], sources=[_SOURCE],
                                          details=details))

    def done(self) -> SpeciesPlan:
        return SpeciesPlan(self.library, tuple(self.rows), tuple(self.refusals),
                           tuple(self.findings))


def _name(plan: _Plan, element: str, chosen: str | None, family: str | None,
          index: PPIndex | None, role: Role) -> tuple[str, str] | None:
    """(file name, which choice named it), or None after a refusal."""
    if chosen:
        return chosen, f"pseudopotential_{'boundaries' if role == 'boundary' else 'species'}"
    if role == "boundary":
        plan.refuse("QM_PP_BOUNDARY_UNCHOSEN",
                    f"A boundary cap of element {element} has no potential chosen; prepqm would "
                    f"write {element}_MT_BLYP_BOUNDARY.psp in its place",
                    f"state hamiltonian.qm.pseudopotential_boundaries.{element}",
                    element=element)
        return None
    if not family:
        plan.refuse("QM_PP_SPECIES_UNCHOSEN",
                    f"Element {element} has no potential: no family and no file is chosen",
                    f"state hamiltonian.qm.pseudopotential_species.{element} or a family",
                    element=element)
        return None
    stem = f"{element}_{family}"
    found = name_variants(index, stem) if index is not None else []
    if len(found) > 1:
        records = index["records"] if index is not None else {}
        plan.findings.append(Finding(
            id="QM_PP_NAME_AMBIGUOUS",
            message=f"{' and '.join(found)} are both installed for {element}; the run names "
                    f"{found[0]}",
            means="the two spellings are different files" if len({
                records[n]["sha256"] for n in found if n in records}) > 1 else
                  "the two spellings hold the same bytes",
            suggestion=f"name the file in hamiltonian.qm.pseudopotential_species.{element} "
                       "to choose the other",
            details={"element": element, "chosen": found[0],
                     "sha256": {n: records[n]["sha256"] for n in found if n in records}}))
    return (found[0] if found else stem), f"family {family}"


def _channels(plan: _Plan, row: SpeciesRow, record: PPRecord, lmax: str | None,
              loc: str | None) -> SpeciesRow | None:
    """The row with the LMAX and LOC CPMD runs, or None after a refusal."""
    potential = record["potential"]
    if potential["format"] == "goedecker":
        if potential["lines_unread"]:
            plan.findings.append(Finding(
                id="QM_PP_PROJECTOR_LINES_UNREAD",
                message=f"{row.name}: its header LMAX {potential['lmax']} makes CPMD read "
                        f"{len(potential['projectors'])} projector line(s); "
                        f"{potential['lines_unread']} further line(s) are not read",
                sources=[_SOURCE], details={"file": row.name, "lmax": potential["lmax"]}))
        if lmax is not None and lmax.upper() != potential["lmax"]:
            plan.findings.append(Finding(
                id="QM_PP_GOEDECKER_LMAX",
                message=f"{row.name}: LMAX={lmax} is chosen for {row.element}; CPMD runs its "
                        f"Goedecker header's LMAX {potential['lmax']} instead",
                sources=[_SOURCE], details={"file": row.name, "chosen": lmax,
                                            "runs": potential["lmax"]}))
        return SpeciesRow(**{**row.__dict__, "lmax": potential["lmax"], "loc": None})
    channels = potential["channels"]
    if lmax is None:
        plan.refuse("QM_PP_LMAX_REQUIRED",
                    f"{row.name} offers channels {','.join(channels)}; no LMAX is chosen for "
                    f"{row.element}" + (f" (its &INFO says LMAX = {record['info_lmax']})"
                                       if record["info_lmax"] else ""),
                    f"state hamiltonian.qm.pseudopotential_lmax.{row.element}",
                    element=row.element, file=row.name, channels=channels,
                    info_lmax=record["info_lmax"])
        return None
    if (lval(lmax) or 0) >= len(channels):
        plan.refuse("QM_PP_LMAX_EXCEEDS_CHANNELS",
                    f"LMAX={lmax} for {row.element} needs more channels than {row.name} "
                    f"offers ({','.join(channels)}); CPMD stops reading it after the job starts",
                    f"choose an LMAX of at most {channels[-1]} or another file",
                    element=row.element, file=row.name, channels=channels, chosen=lmax)
        return None
    return SpeciesRow(**{**row.__dict__, "lmax": lmax, "loc": _loc(plan, row, lmax, loc)})


def _loc(plan: _Plan, row: SpeciesRow, lmax: str, loc: str | None) -> str | None:
    """The LOC CPMD keeps: one above LMAX is dropped for LMAX + 1 (``ratom_utils.mod.F90``),
    and said."""
    if loc is None or (lval(loc) or 0) <= (lval(lmax) or 0):
        return loc
    plan.findings.append(Finding(
        id="QM_PP_LOC_IGNORED",
        message=f"LOC={loc} is above LMAX={lmax} for {row.element}; CPMD ignores it",
        sources=["https://gitlab.com/mimic-project/cpmd/-/blob/72922c3/src/ratom_utils.mod.F90"],
        details={"element": row.element, "file": row.name, "loc": loc, "lmax": lmax}))
    return None


def _species(plan: _Plan, element: str, role: Role, choices: QMChoices,
             index: PPIndex | None) -> None:
    named = _name(plan, element, (choices.boundaries if role == "boundary"
                                  else choices.species).get(element),
                  choices.family, index, role)
    if named is None:
        return
    name, source = named
    if len(name.encode()) > _NAME_BYTES or "\x00" in name:
        plan.refuse("QM_PP_NAME_TOO_LONG",
                    f"{name} is longer than CPMD's {_NAME_BYTES}-byte species name",
                    "copy or link the file under a shorter name in the library",
                    element=element, file=name)
        return
    row = SpeciesRow(element=element, role=role, name=name, source=source)
    if index is None:
        lmax = choices.lmax.get(element)
        if lmax is None and role == "core":
            plan.refuse("QM_PP_LMAX_REQUIRED", f"No LMAX is chosen for {element}",
                        f"state hamiltonian.qm.pseudopotential_lmax.{element}",
                        element=element, file=name)
            return
        plan.rows.append(SpeciesRow(**{**row.__dict__, "lmax": lmax,
                                       "loc": choices.loc.get(element)}))
        return
    record = index["records"].get(name)
    if record is None:
        why = index["unread"].get(name)
        plan.refuse("QM_PP_UNREAD" if why else "QM_PP_MISSING",
                    f"{name} for {element} in {index['directory']}: "
                    + (why or "no such file"),
                    "install the exact file in the library or choose another; nothing is "
                    "downloaded or substituted", element=element, file=name,
                    library=index["directory"])
        return
    if record["atomic_number"] != ATOMIC_NUMBERS.get(element):
        plan.refuse("QM_PP_ELEMENT_MISMATCH",
                    f"{name} states Z={record['atomic_number']}, not element {element}",
                    "choose a file of this element", element=element, file=name)
        return
    row = SpeciesRow(**{**row.__dict__, "path": record["path"], "sha256": record["sha256"],
                        "valence": record["valence"], "xc_code": record["xc_code"],
                        "xc_alpha": record["xc_alpha"], "hard": hardness(record)})
    checked = _channels(plan, row, record, choices.lmax.get(element),
                        choices.loc.get(element))
    if checked is not None:
        plan.rows.append(checked)


def plan_species(choices: QMChoices, core: Mapping[str, int], caps: Mapping[str, int],
                 index: PPIndex | None, *, regions_known: bool = True) -> SpeciesPlan:
    """Each core and cap element's file, LMAX and LOC, in the order given, with every
    refusal. An element counted 0 is only chosen: when the regions are known it is resolved
    but never refused. An unknown library (``index`` None) leaves files named but unread."""
    plan = _Plan(index["directory"] if index is not None else None)
    roles: tuple[tuple[Role, Mapping[str, int]], ...] = (("core", core), ("boundary", caps))
    for role, elements in roles:
        for element, count in elements.items():
            plan.required = count > 0 or not regions_known
            _species(plan, element, role, choices, index)
    plan.required = True
    refusals, findings = xc_check(tuple(plan.rows), choices)
    plan.refusals += refusals
    plan.findings += findings
    return plan.done()


def pp_table(plan: SpeciesPlan) -> str:
    """The table prepqm reads (``-pp``: element, file, boundary file, labels, LMAX, LOC), one
    row per element of the plan; a cap's element shares its row's LMAX, which a Goedecker
    cap's own header overrides in CPMD."""
    core = {r.element: r for r in plan.rows if r.role == "core"}
    caps = {r.element: r for r in plan.rows if r.role == "boundary"}
    lines = []
    for element in dict.fromkeys([*core, *caps]):
        row, cap = core.get(element), caps.get(element)
        lmax = (row.lmax if row else None) or (cap.lmax if cap else None) or "-"
        loc = (row.loc if row else None) or "-"
        lines.append(f"{element} {row.name if row else '-'} {cap.name if cap else '-'} "
                     f"KLEINMAN-BYLANDER {lmax} {loc}\n")
    return "".join(lines)


class MimicSpecies:
    """The adapter's species capability: the launch environment's library, indexed."""

    def resolve_species(self, ctx: ToolContext, choices: QMChoices, core: Mapping[str, int],
                        caps: Mapping[str, int], *, regions_known: bool = True) -> SpeciesPlan:
        from myrmidon.engines.mimic.pp_runtime import launch_lookup

        # a preview has no study: the environment script runs where studies live
        lookup = launch_lookup(ctx, ctx.workspace.root if ctx.workspace
                               else Path(ctx.config.studies_root).expanduser())
        library = lookup.value.library
        reading = index_library(library) if library is not None and library.is_absolute() \
            else None
        if reading is None or reading.unread:
            plan = plan_species(choices, core, caps, None, regions_known=regions_known)
            why = ("the launch environment cannot be read" if lookup.unread else
                   "no absolute library is configured" if reading is None else
                   reading.unread[0].reason)
            return SpeciesPlan(None, plan.rows, plan.refusals, (*plan.findings, Finding(
                id="QM_PP_LIBRARY_UNKNOWN",
                message=f"The pseudopotential library is unknown: {why}; files are named, "
                        "not read", suggestion="configure PP_LIBRARY_PATH in the engine "
                        "environment")))
        return plan_species(choices, core, caps, reading.value, regions_known=regions_known)
