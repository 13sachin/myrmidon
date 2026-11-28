"""A region's CPMD species from the QM part's explicit per-element choices, and the engine
traps that refuse them before any spend: a file CPMD cannot open or read, of another element,
named past CPMD's 40 bytes; a numeric file with no LMAX or fewer columns than its LMAX needs
(``recpnew_utils.mod.F90:360-363``); a file of another XC than the functional, which CPMD
only warns of (``:215-240``). Choosing the files is the scientist's (the qmmm skills)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from myrmidon.core.manifest import Manifest, ResolvedSelection
from myrmidon.core.simulation import SimulationSpec
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Check, Finding, Precondition
from myrmidon.engines.mimic.pp_library import PPRecord, lval, read_potential
from myrmidon.engines.qm import QMEvidence
from myrmidon.engines.reading import Reading
from myrmidon.knowledge.catalog import load

_SOURCE = "https://gitlab.com/mimic-project/cpmd/-/blob/72922c3/src/recpnew_utils.mod.F90"
#: a researcher's decision with this target accepts the mismatch for the functional and the
#: files (name -> sha256) its keys state
XC_MISMATCH = Check(id="QM_PP_XC_MISMATCH", sources=(_SOURCE,), stops=True, decided=True)
Accepted = set[tuple[str, str, str]]


@dataclass(frozen=True)
class Row:
    element: str
    role: str  # core | boundary
    name: str
    sha256: str | None = None
    valence: int | None = None


@dataclass
class Plan:
    rows: list[Row] = field(default_factory=list)
    refusals: list[Finding] = field(default_factory=list)

    def refuse(self, code: str, message: str, suggestion: str, **details) -> None:
        self.refusals.append(Precondition(id=code, message=message, suggestion=suggestion,
                                          needs=["hamiltonian.qm"], sources=[_SOURCE],
                                          details=details))

    def valence(self, core: Mapping[str, int], caps: Mapping[str, int]) -> int | None:
        """Sum of each atom's potential valence; None when any atom's is unknown."""
        by = {(r.role, r.element): r.valence for r in self.rows}
        counts = [(by.get((role, el)), n) for role, side in (("core", core), ("boundary", caps))
                  for el, n in side.items()]
        return None if any(v is None for v, _ in counts) else sum(v * n for v, n in counts)


def xc_accepted(rules: list) -> Accepted:
    """(functional, file, sha256) each of the researcher's lock ``rules`` on
    ``QM_PP_XC_MISMATCH`` holds."""
    return {(str(d.keys.get("functional")), name, str(sha)) for d in rules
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


def check_row(plan: Plan, element: str, name: str, record: PPRecord, lmax: str | None,
              functional: str | None, accepted: Accepted) -> bool:
    """Whether CPMD runs this file as chosen: its XC is the functional's (or a decision accepts
    these bytes), and a numeric file has an LMAX its columns hold. A Goedecker file's own
    header sets its LMAX."""
    table = load("cpmd").decomposition["xc_pseudo_codes"]
    code, alpha, sha = pseudo_code(functional), record["xc_alpha"], record["sha256"]
    if functional and (record["xc_code"] != code or alpha is None
                       or abs(alpha - table["salpha"]) > table["salpha_tolerance"]) \
            and (functional, name, sha) not in accepted:
        plan.refuse(XC_MISMATCH.id, f"{name} was generated with XC {record['xc']}; {functional}"
                    f" is code {code}; CPMD only warns and runs", "choose a file of this "
                    f"functional, or decide on target {XC_MISMATCH.id} with keys functional and "
                    f"{name}: <its sha256>", file=name, sha256=sha, functional=functional)
        return False
    channels = record["potential"]["channels"]
    if record["potential"]["format"] == "goedecker":
        return True
    if lmax is None:
        plan.refuse("QM_PP_LMAX_REQUIRED", f"{name} offers channels {','.join(channels)}; no "
                    f"LMAX is chosen for {element}", f"state pseudopotential_lmax.{element}",
                    file=name, channels=channels)
        return False
    if (lval(lmax) or 0) >= len(channels):
        plan.refuse("QM_PP_LMAX_EXCEEDS_CHANNELS", f"LMAX={lmax} needs more channels than "
                    f"{name} offers ({','.join(channels)}); CPMD stops reading it after the job "
                    "starts", f"choose an LMAX of at most {channels[-1]}", file=name,
                    channels=channels, chosen=lmax)
        return False
    return True


def plan_species(qm: Mapping[str, Any], core: Mapping[str, int], caps: Mapping[str, int],
                 library: Path | None, accepted: Accepted | None = None) -> Plan:
    """Each core and cap element's chosen file read from ``library`` and checked; with no
    library the files are named, not read."""
    from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS

    plan = Plan()
    lmax = qm.get("pseudopotential_lmax") or {}
    for role, side, key in (("core", core, "pseudopotential_species"),
                            ("boundary", caps, "pseudopotential_boundaries")):
        for element in side:
            name = (qm.get(key) or {}).get(element)
            record = read_potential(library / name) if name and library else Reading(None)
            if not name:
                plan.refuse(f"QM_PP_{'BOUNDARY' if role == 'boundary' else 'SPECIES'}_UNCHOSEN",
                            f"{element} ({role}) has no potential file chosen",
                            f"state hamiltonian.qm.{key}.{element}", element=element)
            elif len(name.encode()) > 40:
                plan.refuse("QM_PP_NAME_TOO_LONG", f"{name} is longer than CPMD's 40-byte "
                            "species name", "link the file under a shorter name", file=name)
            elif library is None:
                if role == "core" and element not in lmax:
                    plan.refuse("QM_PP_LMAX_REQUIRED", f"No LMAX is chosen for {element}",
                                f"state pseudopotential_lmax.{element}", file=name)
                plan.rows.append(Row(element, role, name))
            elif record.value is None:
                missing = not (library / name).is_file()
                plan.refuse("QM_PP_MISSING" if missing else "QM_PP_UNREAD",
                            f"{name} for {element} in {library}: "
                            + ("no such file" if missing else record.unread[0].reason),
                            "install the exact file; nothing is downloaded or substituted",
                            file=name, library=str(library))
            elif record.value["atomic_number"] != ATOMIC_NUMBERS.get(element):
                plan.refuse("QM_PP_ELEMENT_MISMATCH", f"{name} is not a potential of {element}",
                            "choose a file of this element", file=name)
            elif check_row(plan, element, name, record.value,
                           lmax.get(element) if role == "core" else lmax.get(element, "S"),
                           qm.get("functional"), accepted or set()):
                plan.rows.append(Row(element, role, name, record.value["sha256"],
                                     record.value["valence"]))
    return plan


def pp_table(qm: Mapping[str, Any]) -> str:
    """prepqm's ``-pp`` table (element, file, cap file, labels, LMAX, LOC), one row per element
    the choices name, in their order; a cap shares its element's LMAX, which a Goedecker
    cap's header overrides in CPMD."""
    species = qm.get("pseudopotential_species") or {}
    caps = qm.get("pseudopotential_boundaries") or {}
    lmax, loc = qm.get("pseudopotential_lmax") or {}, qm.get("pseudopotential_loc") or {}
    return "".join(f"{el} {species.get(el, '-')} {caps.get(el, '-')} KLEINMAN-BYLANDER "
                   f"{lmax.get(el, '-')} {loc.get(el, '-')}\n"
                   for el in dict.fromkeys([*lmax, *species, *caps]))


@dataclass(frozen=True)
class Atoms:
    core: dict[str, int]
    caps: dict[str, int]
    ordinals: tuple[int, ...]


def regions(ctx: ToolContext, spec: SimulationSpec, manifest: Manifest | None
            ) -> dict[str, Atoms | None]:
    """Each QM stage's core and cap atoms and element counts, from its pinned selections."""
    from myrmidon.analysis.selection import protocol_selection
    from myrmidon.knowledge.methods import element_counts

    out: dict[str, Atoms | None] = {}
    for stage in spec.stages:
        if stage.qm_region is None or stage.regime == "mm":
            continue
        out[stage.name] = None
        if manifest is None:
            continue
        refs = [*stage.qm_region.components, *(b.cap.selection()
                                               for b in stage.qm_region.boundaries)]
        found = [protocol_selection(ctx, spec, ref, manifest) for ref in refs]
        if not all(isinstance(s, ResolvedSelection) for s in found):
            continue
        split = len(stage.qm_region.components)
        atoms = [[a for s in side if isinstance(s, ResolvedSelection) for a in s.atoms()]
                 for side in (found[:split], found[split:])]
        core, caps = element_counts(manifest, atoms[0]), element_counts(manifest, atoms[1])
        if core is not None and caps is not None:
            out[stage.name] = Atoms(core, caps, tuple(sorted({*atoms[0], *atoms[1]})))
    return out


def qm_values(spec: SimulationSpec) -> dict[str, Any]:
    """The QM part's values, preset and protocol merged (``knowledge/methods.py``)."""
    from myrmidon.knowledge.methods import MethodStore, methods_for

    return {k: v for k, (v, _) in methods_for(spec, MethodStore.default(), None)
            .values.get("qm", {}).items()}


def resolve_species(ctx: ToolContext, spec: SimulationSpec, qm: Mapping[str, Any],
                    found: Mapping[str, Atoms | None], rules: Sequence = ()) -> Plan:
    """Every element the regions hold checked against the launch library; every element the
    choices name when a region is unresolved. A potential whose functional differs is
    accepted where one of the researcher's lock ``rules`` accepts it."""
    from myrmidon.engines.mimic.pp_runtime import launch_lookup

    if found and all(found.values()):
        core = {el: 1 for a in found.values() if a for el in a.core}
        caps = {el: 1 for a in found.values() if a for el in a.caps}
    else:
        core = dict.fromkeys([*(qm.get("pseudopotential_species") or {}),
                              *(qm.get("pseudopotential_lmax") or {})], 1)
        caps = dict.fromkeys(qm.get("pseudopotential_boundaries") or {}, 1)
    library = launch_lookup(ctx, ctx.workspace.root if ctx.workspace else
                            Path(ctx.config.studies_root).expanduser()).value.library
    return plan_species(qm, core, caps, library if library and library.is_absolute() else None,
                        xc_accepted(list(rules)))


def evidence(ctx: ToolContext, spec: SimulationSpec, manifest: Manifest | None,
             rules: Sequence = ()) -> QMEvidence:
    """What refuses the protocol's QM potentials before any spend, under the researcher's
    lock ``rules``, and whether they resolve."""
    qm = qm_values(spec)
    if not qm:
        return QMEvidence()
    found = regions(ctx, spec, manifest)
    plan = resolve_species(ctx, spec, qm, found, rules)
    elements = tuple(sorted({el for a in found.values() if a for el in (*a.core, *a.caps)}))
    known = bool(found) and all(found.values()) and all(r.sha256 for r in plan.rows)
    verdict = "incompatible" if plan.refusals else "compatible" if known else "unknown"
    reason = ("; ".join(f.message for f in plan.refusals) if plan.refusals else
              "every element's potential resolves in the library" if known else
              "the library or a region's elements are unknown")
    return QMEvidence(tuple(plan.refusals), verdict, elements, reason)
