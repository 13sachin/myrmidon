"""Quantum-region electron, spin and element evidence from prepared species."""

from myrmidon.core.validation import Check, Finding
from myrmidon.engines.mimic.pp_library import pseudopotential_species
from myrmidon.engines.mimic.system import electron_count, heavy_species_all_s, spin_state


def region_chemistry(sections: dict[str, list[str]], charge: int | None,
                     selections: list[str], guessed: dict[str, str]
                     ) -> tuple[dict, list[Finding]]:
    """What the selection decides of the region's chemistry, for its sidecar, and what CPMD
    would run silently on it. ``charge`` is the integer the selected atoms' topology charges
    sum to, None when they sum to no integer. A region with boundary atoms has an electron
    count their pseudopotentials' valence decides, so neither count nor spin is derived here."""
    cut = sum(cmd.strip().lower().startswith("add-bound") for cmd in selections)
    bound = cut > 0
    multiplicity, why, electrons, total = None, "", None, None
    if bound:
        why = "the region has boundary atoms, whose pseudopotentials' valence decides its electrons"
    elif charge is None:
        why = "the selected atoms' topology charges sum to no integer, so the charge is open"
    else:
        multiplicity, why = spin_state(sections, charge)
        valence = pseudopotential_species(sections).value["valence_sum"]
        electrons = valence - charge if valence is not None else None
        total = electron_count(sections, charge)
    chemistry = {"charge": charge, "multiplicity": multiplicity, "spin_why": why,
                 "boundary_atoms": bound, "cut_bonds": cut,
                 "electrons": electrons, "electrons_all": total, "guessed_elements": guessed}
    return chemistry, region_findings(total, multiplicity, heavy_species_all_s(sections))


# real prepqm on a topology with no -pp writes every species LMAX=S
PP_LMAX_ALL_S = Check(id="PP_LMAX_ALL_S_ON_HEAVY_ATOMS",
                      sources=("tests/fixtures/mimicpy/prepqm_acetone.inp",),
                      sha256="e5855dfe71e058a84a07e23b2bbac4415c14930a1e634392aedcb6d74dad15af")
MULTIPLICITY_PARITY = Check(id="QM_MULTIPLICITY_PARITY", sources=(
    "https://gitlab.com/mimic-project/cpmd/-/tree/72922c3/doc/manual/manual.tex"
    "#system-multiplicity",))
ELEMENT_GUESS = Check(id="QM_ELEMENT_GUESS_DIFFERS", sources=(
    "tests/fixtures/mimicpy/prepqm_acetone.err", "src/myrmidon/knowledge/elements.json"))
SELECTION_NUMBERING = Check(id="QM_SELECTION_NUMBERING", sources=(
    "mimicpy/topology/mpt.py::Mpt.select",))
CHECKS = (PP_LMAX_ALL_S, MULTIPLICITY_PARITY, ELEMENT_GUESS, SELECTION_NUMBERING)


def region_findings(electrons: int | None, multiplicity: int | None,
                    heavy_lmax_s: list[str] = ()) -> list[Finding]:
    """What CPMD would run silently on this region: a spin its electrons cannot have, heavy
    atoms whose pseudopotentials prepqm wrote with no p channel."""
    out: list[Finding] = []
    if heavy_lmax_s:
        out.append(PP_LMAX_ALL_S.finding(
            f"the QM region's {', '.join(heavy_lmax_s)} carry LMAX=S",
            means="prepqm gives every species LMAX=S when no pseudopotential table names its "
            "channels; a non-hydrogen atom needs its p channel (a norm-conserving "
            "Troullier-Martins C, N or O is LMAX=P), or CPMD computes its nonlocal term with too "
            "few projectors and says nothing",
            suggestion="pp_info naming each element's file and LMAX, and select the region "
            "again"))
    if (electrons is not None and multiplicity is not None
            and electrons % 2 != (multiplicity - 1) % 2):
        out.append(MULTIPLICITY_PARITY.finding(
            f"multiplicity {multiplicity} for {electrons} electrons",
            means="a multiplicity of 2S+1 needs 2S unpaired electrons: an even count cannot be "
            "a doublet, an odd one cannot be a singlet; CPMD would run a state the region "
            "cannot have",
            suggestion="check the QM region's charge and the multiplicity against its "
            "electrons"))
    return out


def element_guess_findings(manifest, selected: list[int], guessed: dict[str, str]) -> list[Finding]:
    """Compare prepqm's guessed types with mass-derived elements on the selected atom identities."""
    if not guessed:
        return []
    mismatches, unknown = [], []
    for ordinal in selected:
        found = manifest.atom(ordinal) if manifest is not None else None
        if found is None:
            unknown.append(ordinal)
            continue
        component, atom = found
        if atom.atom_type is None:
            unknown.append(ordinal)
            continue
        if atom.atom_type not in guessed:
            continue
        if atom.element is None:
            unknown.append(ordinal)
        elif atom.element != guessed[atom.atom_type]:
            mismatches.append({"atom": ordinal, "component": component, "name": atom.name,
                               "type": atom.atom_type, "manifest": atom.element,
                               "guessed": guessed[atom.atom_type]})
    findings = []
    if mismatches:
        findings.append(ELEMENT_GUESS.finding(
            "Preparer element guesses differ from topology masses.").model_copy(
                update={"details": {"mismatches": mismatches}}))
    if unknown:
        findings.append(Finding(id="QM_ELEMENT_GUESS_UNVERIFIED",
                                message="Manifest elements cannot verify these guesses.",
                                details={"atoms": unknown}))
    return findings
