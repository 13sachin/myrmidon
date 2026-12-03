"""Explicit original-atom C–C cuts, their charge remainder and actual species assignment."""

import math
from dataclasses import dataclass

from myrmidon.core.manifest import Manifest
from myrmidon.core.validation import Precondition
from myrmidon.engines.mimic.cpmd_deck import qm_atom_order
from myrmidon.engines.mimic.pp_library import SpeciesCounts
from myrmidon.engines.mimic.qm_region import PotentialTableError
from myrmidon.engines.partner import TopologyGraph
from myrmidon.engines.qm import PartitionRequest, ResolvedBoundary
from myrmidon.engines.reading import Reading
from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS

#: the section of a ``Reading`` whose rows say the table's potentials differ from the atoms
POTENTIAL_TABLE = "potential table"


@dataclass(frozen=True)
class ResidueRemainder:
    label: str
    atoms: tuple[int, ...]
    charge: float


@dataclass(frozen=True)
class BoundaryState:
    pairs: tuple[ResolvedBoundary, ...]
    core: tuple[int, ...]
    leftovers: tuple[ResidueRemainder, ...]
    graph_sha256: str
    potentials: dict[str, str]
    source_identity: str | None = None
    #: the classical charge left active in the coupled run: the sum of the MM charges of the
    #: atoms outside the QM group. The caps are original MM atoms that join the QM group
    #: (``add-bound``), not added link atoms, so the group is core plus caps, and MiMiC's
    #: GROMACS zeroes the charges of exactly those atoms: every other atom keeps its own.
    mm_remaining_charge: float = 0.0

    def record(self) -> dict:
        return {"boundaries": [{"core": p.core, "cap": p.cap} for p in self.pairs],
                "core_atoms": list(self.core),
                "mm_residue_remainders": [{"residue": r.label, "atoms": list(r.atoms),
                                           "charge": r.charge} for r in self.leftovers],
                "mm_remaining_charge": self.mm_remaining_charge,
                "connectivity_sha256": self.graph_sha256,
                "potential_table": self.potentials,
                "boundary_source_sha256": self.source_identity}


def boundary_refusal(message: str) -> Precondition:
    return Precondition(id="QM_BOUNDARY_UNVERIFIED", message=message,
                        needs=["qm_region.boundaries"],
                        suggestion="state distinct original bonded C–C core/cap pairs, all cuts, "
                                   "and explicit physical charge and multiplicity")


def potential_table_refusal(message: str) -> Precondition:
    """The table prepqm reads with ``-pp`` is at fault, not the cut."""
    return Precondition(id="QM_POTENTIAL_TABLE_INVALID", message=message, needs=["pp_info"],
                        suggestion="pass pp_info pointing to a 6-column whitespace table: "
                                   "<El> <pp_name> <pp_bound_name|-> <labels> <lmax> <loc|-> "
                                   "(e.g. 'C C_MT_BLYP C_CAP_BLYP_KOMIN KLEINMAN-BYLANDER P -')")


def refusal_for(exc: ValueError) -> Precondition:
    """The refusal that names the input a validation error is about: the table or the cut."""
    make = potential_table_refusal if isinstance(exc, PotentialTableError) else boundary_refusal
    return make(str(exc))


def assignment_refusals(read: Reading[dict]) -> list[Precondition]:
    """One refusal per input the written deck contradicts: the table, then the cut."""
    table = "; ".join(u.reason for u in read.unread if u.section == POTENTIAL_TABLE)
    cut = "; ".join(u.reason for u in read.unread if u.section != POTENTIAL_TABLE)
    return [make(text) for make, text in ((potential_table_refusal, table),
                                          (boundary_refusal, cut)) if text]


def validate_boundary(request: PartitionRequest, graph: TopologyGraph,
                      potentials: dict[str, str]) -> BoundaryState:
    """Validate source identities, complete cuts and original cap membership before prepqm."""
    selection = request.resolution
    manifest, core, pairs = selection.manifest, set(selection.atoms), selection.boundaries
    if manifest is None or len(pairs) != len(request.boundaries) or not pairs:
        raise ValueError("boundary endpoints or core atom identity are unresolved")
    if not potentials.get("C.pp_bound_name") or not potentials.get("C.pp_name"):
        raise PotentialTableError(
            "explicit normal and boundary carbon potential filenames are required")
    if request.charge is None or request.multiplicity is None:
        raise ValueError("a covalent boundary needs explicit physical charge and multiplicity")
    for i, (name, charge) in enumerate(zip(graph.names, graph.charges, strict=True), 1):
        held = manifest.atom(i)
        if held is None or held[1].name != name or held[1].charge is None or not math.isclose(
                held[1].charge, charge, abs_tol=1e-7):
            raise ValueError(f"graph atom {i} does not match the manifest identity/charge")
    if manifest.atom(len(graph.names) + 1) is not None:
        raise ValueError("graph does not cover all manifest atoms")
    caps = [pair.cap for pair in pairs]
    if len(set(caps)) != len(caps) or set(caps) & core:
        raise ValueError("each cap must be a distinct original atom outside the core")
    declared = set()
    for pair in pairs:
        if pair.core not in core or tuple(sorted((pair.core, pair.cap))) not in graph.edges:
            raise ValueError("declared boundary must join its selected core to a bonded cap")
        for ordinal in (pair.core, pair.cap):
            held = manifest.atom(ordinal)
            if held is None or held[1].element != "C":
                raise ValueError("only verified carbon–carbon boundary chemistry is supported")
        declared.add((pair.core, pair.cap))
    cuts = {(a, b) if a in core else (b, a) for a, b in graph.edges if (a in core) != (b in core)}
    if cuts != declared:
        raise ValueError(f"all core-to-outside cuts must be declared exactly: {sorted(cuts)}")
    final = core | set(caps)
    leftovers = _remainders(manifest, final, graph.charges)
    remaining = round(sum(q for i, q in enumerate(graph.charges, 1) if i not in final), 6)
    return BoundaryState(pairs, tuple(sorted(core)), leftovers,
                         graph.source_sha256, potentials, mm_remaining_charge=remaining)


def _remainders(manifest: Manifest, selected: set[int],
                charges: tuple[float, ...]) -> tuple[ResidueRemainder, ...]:
    """Account once for each affected residue or specific population copy, by global IDs."""
    from myrmidon.analysis.selection import _residue_rows, _residue_span

    leftovers = []
    for lo, hi in sorted({_residue_span(manifest, atom) for atom in selected}):
        members = set(range(lo, hi))
        rows = list(_residue_rows(manifest, members))
        if rows:
            residue = rows[0][0]
            label = residue.label or f"{residue.resname} {residue.number}"
        else:
            held = manifest.atom(lo)
            if held is None:
                raise ValueError("residue remainder has no manifest atom identity")
            component, atom = held
            label = f"{component} {atom.resname}"
        remaining = tuple(sorted(members - selected))
        leftovers.append(ResidueRemainder(label, remaining,
                         sum(charges[i - 1] for i in remaining)))
    return tuple(leftovers)


def boundary_assignment(request: PartitionRequest, state: BoundaryState,
                        sections: dict[str, list[str]], counts: SpeciesCounts,
                        selected: list[int]) -> Reading[dict]:
    """Verify each written target's PP atomic identity and cap valence through OVERLAPS."""
    read: Reading[dict] = Reading({})
    manifest = request.resolution.manifest
    species = [row for row in counts["species"] for _ in range(row["count"])]
    n_mm = sum(c.copies * c.atoms_per_copy for c in manifest.components) if manifest else 0
    mapped = qm_atom_order(sections, len(species), n_mm)
    read.unread.extend(mapped.unread)
    caps = {pair.cap for pair in state.pairs}
    expected = set(state.core) | caps
    if len(selected) != len(expected) or set(selected) != expected or set(mapped.value) != expected:
        read.skip("boundary assignment", str(selected),
                  "written QM group differs from core plus caps")
    assignments = []
    for ordinal, row in zip(mapped.value, species, strict=False):
        metadata = row["metadata"]
        held = manifest.atom(ordinal) if manifest else None
        element = held[1].element if held else None
        if metadata is None or metadata["atomic_number"] != ATOMIC_NUMBERS.get(element):
            read.skip(POTENTIAL_TABLE, str(ordinal), "potential atomic number differs from atom")
            continue
        cap = ordinal in caps
        key = "C.pp_bound_name" if cap else f"{element}.pp_name"
        if row["name"] != state.potentials.get(key):
            read.skip(POTENTIAL_TABLE, str(ordinal),
                      "potential filename differs from selected core/cap table")
        if cap and metadata["valence"] != 1:
            read.skip(POTENTIAL_TABLE, str(ordinal), "carbon boundary potential requires ZV=1")
        assignments.append({"atom": ordinal, "role": "cap" if cap else "core",
                            "potential": row["name"], "valence": metadata["valence"]})
    total = counts["valence_sum"]
    if total is not None and request.charge is not None and request.multiplicity is not None:
        electrons = total - request.charge
        if electrons < request.multiplicity - 1 or electrons % 2 != (request.multiplicity - 1) % 2:
            read.skip("boundary spin", str(electrons),
                      "physical charge/multiplicity violates electron parity")
    read.value = {**state.record(), "atom_pseudopotentials": assignments}
    return read
