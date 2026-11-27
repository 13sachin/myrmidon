"""A region's CPMD species resolved from the QM part's values, and what refuses them before
any spend: a file CPMD cannot open or read, an LMAX beyond a numeric file's columns
(``recpnew_utils.mod.F90:331-366``), a potential of another XC than the functional (CPMD only
warns, ``:215-240``). MiMiCPy's prepqm writes ``{El}_MT_BLYP.psp`` with ``LMAX=S`` for an
element its table lacks, so the table holds every element of the plan. The same row check
reads a deck's own &ATOMS before its submission."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from myrmidon.core.mandate import Mandate
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Check, Finding, Precondition
from myrmidon.engines.mimic.pp_library import (
    PPIndex,
    PPRecord,
    index_library,
    lval,
)
from myrmidon.knowledge.catalog import load

_SOURCE = "https://gitlab.com/mimic-project/cpmd/-/blob/72922c3/src/recpnew_utils.mod.F90"
#: a researcher's decision with this target accepts the mismatch for the functional and the
#: files (name -> sha256) its keys state
XC_MISMATCH = Check(id="QM_PP_XC_MISMATCH", sources=(_SOURCE,), stops=True, decided=True)
Accepted = set[tuple[str, str, str]]


@dataclass(frozen=True)
class Row:
    """One element's potential as a run names and reads it."""

    element: str
    role: str  # core | boundary
    name: str
    path: str | None = None
    sha256: str | None = None
    valence: int | None = None
    lmax: str | None = None
    loc: str | None = None
    hard: str | None = None  # semicore | goedecker: a cutoff to calibrate


@dataclass
class Plan:
    library: str | None
    rows: list[Row] = field(default_factory=list)
    refusals: list[Finding] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    required: bool = True  # an element no known region holds is said, never refused

    def refuse(self, code: str, message: str, suggestion: str, **details) -> None:
        if self.required:
            self.refusals.append(Precondition(id=code, message=message, suggestion=suggestion,
                                              needs=["hamiltonian.qm"], sources=[_SOURCE],
                                              details=details))
        else:
            self.findings.append(Finding(
                id="QM_PP_UNUSED_CHOICE_UNAVAILABLE", sources=[_SOURCE],
                message=message + "; no region holds this element", details={**details,
                                                                            "code": code}))

    def valence(self, core: Mapping[str, int], caps: Mapping[str, int]) -> int | None:
        """Sum of each atom's potential valence; None when any atom's is unknown."""
        by = {(r.role, r.element): r.valence for r in self.rows}
        counts = [(by.get((role, element)), n)
                  for role, side in (("core", core), ("boundary", caps))
                  for element, n in side.items() if n]
        return None if any(v is None for v, _ in counts) else sum(v * n for v, n in counts)


def xc_accepted(mandate: Mandate | None) -> Accepted:
    """(functional, file, sha256) each researcher's decision on ``QM_PP_XC_MISMATCH`` holds."""
    decisions = mandate.decisions.yours if mandate is not None else []
    return {(str(d.keys.get("functional")), name, str(sha)) for d in decisions
            if d.target == XC_MISMATCH.id for name, sha in d.keys.items() if name != "functional"}


def pseudo_code(functional: str | None) -> int:
    """The code CPMD's XC driver compares a potential's with (``cp_xc_env_get_pseudo_code``):
    10 * exchange + correlation over the FUNCTIONAL line's names."""
    table = load("cpmd").decomposition["xc_pseudo_codes"]
    exchange = correlation = 0
    for name in (functional or "").split():
        x, c = table["both"].get(name, (table["exchange"].get(name),
                                        table["correlation"].get(name)))
        if x is not None:
            if exchange:
                exchange = -1 if c is None else 0
                break
            exchange = x
        if c is not None:
            if correlation:
                correlation = 0
                break
            correlation = c
    return 10 * exchange + correlation


def hardness(record: PPRecord) -> str | None:
    """``goedecker``; ``semicore`` when the valence exceeds the element's outer electrons
    (RDKit's periodic table); else None."""
    from rdkit import Chem

    if record["potential"]["format"] == "goedecker":
        return "goedecker"
    outer = Chem.GetPeriodicTable().GetNOuterElecs(record["atomic_number"])
    return "semicore" if record["valence"] > outer else None


def _xc(plan: Plan, row: Row, record: PPRecord, functional: str, accepted: Accepted) -> bool:
    """Whether the file's XC agrees with the functional, or a decision accepts its bytes."""
    table = load("cpmd").decomposition["xc_pseudo_codes"]
    code, alpha = pseudo_code(functional), record["xc_alpha"]
    if record["xc_code"] == code and alpha is not None \
            and abs(alpha - table["salpha"]) <= table["salpha_tolerance"]:
        return True
    said = f"{row.name} was generated with XC {record['xc']}; {functional} is code {code}"
    if (functional, row.name, record["sha256"]) in accepted:
        plan.findings.append(Finding(id="QM_PP_XC_ACCEPTED", message=said + "; decided",
                                     details={"file": row.name, "sha256": record["sha256"]}))
        return True
    plan.refuse(XC_MISMATCH.id, said + "; CPMD only warns and runs",
                f"choose a file of this functional, or decide on target {XC_MISMATCH.id} with "
                f"keys functional and {row.name}: <its sha256>",
                file=row.name, sha256=record["sha256"], functional=functional)
    return False


def check_row(plan: Plan, row: Row, record: PPRecord, lmax: str | None, loc: str | None,
              functional: str | None, accepted: Accepted) -> Row | None:
    """The row with the file's facts and the LMAX and LOC CPMD runs, or None on a refusal."""
    potential = record["potential"]
    row = replace(row, path=record["path"], sha256=record["sha256"], valence=record["valence"],
                  hard=hardness(record))
    if functional and not _xc(plan, row, record, functional, accepted):
        return None
    if potential["format"] == "goedecker":
        if potential["lines_unread"] or (lmax and lmax.upper() != potential["lmax"]):
            plan.findings.append(Finding(
                id="QM_PP_GOEDECKER_HEADER", sources=[_SOURCE],
                message=f"{row.name}: CPMD runs its header LMAX {potential['lmax']} and reads "
                        f"{len(potential['projectors'])} projector line(s), "
                        f"{potential['lines_unread']} more unread",
                details={"file": row.name, "chosen": lmax, "runs": potential["lmax"]}))
        return replace(row, lmax=potential["lmax"])
    channels = potential["channels"]
    if lmax is None:
        hint = f" (its &INFO says LMAX = {record['info_lmax']})" if record["info_lmax"] else ""
        plan.refuse("QM_PP_LMAX_REQUIRED", f"{row.name} offers {','.join(channels)}; no LMAX "
                    f"is chosen for {row.element}{hint}",
                    f"state pseudopotential_lmax.{row.element}", file=row.name,
                    channels=channels, info_lmax=record["info_lmax"])
        return None
    if (lval(lmax) or 0) >= len(channels):
        plan.refuse("QM_PP_LMAX_EXCEEDS_CHANNELS",
                    f"LMAX={lmax} needs more channels than {row.name} offers "
                    f"({','.join(channels)}); CPMD stops reading it after the job starts",
                    f"choose an LMAX of at most {channels[-1]}", file=row.name,
                    channels=channels, chosen=lmax)
        return None
    if loc is not None and (lval(loc) or 0) > (lval(lmax) or 0):
        plan.findings.append(Finding(id="QM_PP_LOC_IGNORED", details={"file": row.name},
                                     message=f"LOC={loc} is above LMAX={lmax} for "
                                             f"{row.element}; CPMD ignores it"))
        loc = None
    return replace(row, lmax=lmax, loc=loc)


def _name(plan: Plan, element: str, role: str, qm: Mapping[str, Any],
          index: PPIndex | None) -> str | None:
    """The file the run names for an element: the one chosen, else the family's, bare
    spelling before ``.psp``; None after a refusal."""
    key = "pseudopotential_boundaries" if role == "boundary" else "pseudopotential_species"
    family = qm.get("pseudopotentials")
    if element in (qm.get(key) or {}):
        return qm[key][element]
    if role == "boundary" or not family:
        plan.refuse(f"QM_PP_{'BOUNDARY' if role == 'boundary' else 'SPECIES'}_UNCHOSEN",
                    f"{element} ({role}) has no potential chosen", f"state {key}.{element}",
                    element=element)
        return None
    stem = f"{element}_{family}"
    found = [n for n in (stem, f"{stem}.psp")
             if index is not None and (n in index["records"] or n in index["unread"])]
    if len(found) > 1 and index is not None:
        plan.findings.append(Finding(
            id="QM_PP_NAME_AMBIGUOUS", message=f"{' and '.join(found)} are both installed; "
            f"the run names {found[0]}", details={"element": element, "sha256": {
                n: index["records"][n]["sha256"] for n in found if n in index["records"]}}))
    return found[0] if found else stem


def _species(plan: Plan, element: str, role: str, qm: Mapping[str, Any],
             index: PPIndex | None, accepted: Accepted) -> None:
    from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS

    name = _name(plan, element, role, qm, index)
    lmax = (qm.get("pseudopotential_lmax") or {}).get(element)
    loc = (qm.get("pseudopotential_loc") or {}).get(element)
    if name is None:
        return
    if len(name.encode()) > 40:
        plan.refuse("QM_PP_NAME_TOO_LONG", f"{name} is longer than CPMD's 40-byte species "
                    "name", "link the file under a shorter name", file=name)
    elif index is None:
        if lmax is None and role == "core":
            plan.refuse("QM_PP_LMAX_REQUIRED", f"No LMAX is chosen for {element}",
                        f"state pseudopotential_lmax.{element}", file=name)
        else:
            plan.rows.append(Row(element, role, name, lmax=lmax, loc=loc))
    elif name not in index["records"]:
        why = index["unread"].get(name)
        plan.refuse("QM_PP_UNREAD" if why else "QM_PP_MISSING",
                    f"{name} for {element} in {index['directory']}: {why or 'no such file'}",
                    "install the exact file; nothing is downloaded or substituted",
                    file=name, library=index["directory"])
    elif index["records"][name]["atomic_number"] != ATOMIC_NUMBERS.get(element):
        plan.refuse("QM_PP_ELEMENT_MISMATCH", f"{name} is not a potential of {element}",
                    "choose a file of this element", file=name)
    elif row := check_row(plan, Row(element, role, name), index["records"][name], lmax, loc,
                          qm.get("functional"), accepted):
        plan.rows.append(row)


def plan_species(qm: Mapping[str, Any], core: Mapping[str, int], caps: Mapping[str, int],
                 index: PPIndex | None, accepted: Accepted | None = None, *,
                 regions_known: bool = True) -> Plan:
    """Each core and cap element's file, LMAX and LOC in the order given. An element counted
    0 is only chosen: with the regions known it is resolved but never refused. With no
    library (``index`` None) files are named and the chosen channels kept."""
    plan = Plan(index["directory"] if index is not None else None)
    for role, side in (("core", core), ("boundary", caps)):
        for element, count in side.items():
            plan.required = count > 0 or not regions_known
            _species(plan, element, role, qm, index, accepted or set())
    plan.required = True
    return plan


def chosen_elements(qm: Mapping[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    """Every element given a file or a channel and every cap element, counted 0, in order."""
    named = [*(qm.get("pseudopotential_lmax") or {}), *(qm.get("pseudopotential_species") or {}),
             *(qm.get("pseudopotential_loc") or {})]
    return dict.fromkeys(named, 0), dict.fromkeys(qm.get("pseudopotential_boundaries") or {}, 0)


def resolve_species(ctx: ToolContext, qm: Mapping[str, Any], core: Mapping[str, int],
                    caps: Mapping[str, int], accepted: Accepted, *,
                    regions_known: bool = True) -> Plan:
    """The plan against the launch environment's library; an unknown library is said."""
    from myrmidon.engines.mimic.pp_runtime import launch_lookup

    # a preview has no study: the environment script runs where studies live
    lookup = launch_lookup(ctx, ctx.workspace.root if ctx.workspace
                           else Path(ctx.config.studies_root).expanduser())
    library = lookup.value.library
    reading = index_library(library) if library is not None and library.is_absolute() else None
    if reading is not None and not reading.unread:
        return plan_species(qm, core, caps, reading.value, accepted, regions_known=regions_known)
    plan = plan_species(qm, core, caps, None, accepted, regions_known=regions_known)
    plan.findings.append(Finding(id="QM_PP_LIBRARY_UNKNOWN", message="The pseudopotential "
                                 "library is unknown here; files are named, not read",
                                 suggestion="configure PP_LIBRARY_PATH in the engine environment"))
    return plan


def pp_table(plan: Plan) -> str:
    """prepqm's ``-pp`` table (element, file, cap file, labels, LMAX, LOC), one row per
    element; a cap shares its element's LMAX, which a Goedecker cap's header overrides."""
    core = {r.element: r for r in plan.rows if r.role == "core"}
    caps = {r.element: r for r in plan.rows if r.role == "boundary"}
    lines = []
    for element in dict.fromkeys([*core, *caps]):
        row, cap = core.get(element), caps.get(element)
        lines.append(f"{element} {row.name if row else '-'} {cap.name if cap else '-'} "
                     f"KLEINMAN-BYLANDER {(row or cap).lmax or '-'} "
                     f"{(row.loc if row else None) or '-'}\n")
    return "".join(lines)
