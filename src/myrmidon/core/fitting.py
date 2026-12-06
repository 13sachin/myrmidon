"""What force matching found, as typed results the ledger reads back: a reference dataset's
hygiene, split and parent-force-field baseline, and each candidate parameter revision's
errors, parameter shifts and identifiability.

Engine-neutral: an engine's force matcher (``engines/fitting.py::ForceMatcher``) fills them,
and the report reads them from the ledger by type. Forces are in kJ mol^-1 nm^-1; a relative
error is an RMS difference over the RMS of the reference.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.core.observation import Result

#: the topological roles a QM atom plays in a fit, by what moves and what is held: the
#: fitted molecule's heavy atoms and hydrogens, the atoms within the covalent-boundary reset
#: depth, and QM solvent or other QM molecules whose parameters stay the parent's
ROLES = ("target_heavy", "target_hydrogen", "boundary_buffer", "pinned_solvent",
         "pinned_spectators")

FitStage = Literal["charges", "bonded", "lj"]
#: the role a group of reference configurations plays: fitted, compared on, or held sealed
#: until one candidate is frozen
SplitRole = Literal["training", "selection", "final"]


class ResidualGroup(BaseModel):
    """RMS(F_QM/MM - F_MM) over one group of QM atoms: a role of :data:`ROLES`, a component
    of the region (``component:<molecule>``) or an atom type (``atomtype:<type>``)."""

    group: str
    atoms: int
    force_rmse: float
    relative_force_rmse: float


class ForceErrors(BaseModel):
    """How a parameter set reproduces the reference forces on the QM atoms over a set of
    frames, in all and by group."""

    frames: int
    force_rmse: float
    relative_force_rmse: float
    groups: list[ResidualGroup] = Field(default_factory=list)


class ParameterShift(BaseModel):
    """One parameter of the QM atoms as the parent topology and the fitted one state it."""

    term: Literal["charge", "bond", "angle", "dihedral", "improper", "lennard_jones"]
    atoms: list[str]
    quantity: str
    parent: float
    fitted: float


class IdentifiabilityReport(BaseModel):
    """How well the reference forces determine the fitted Lennard-Jones parameters: the
    singular values of the weighted Jacobian in relative parameter units, its condition
    number and weakest direction, and the relative action-reaction imbalance of the pair
    forces between the fitted atoms and their contact shell (None where not measured)."""

    parameters: list[str]
    singular_values: list[float]
    condition_number: float
    weak_direction: list[float] = Field(default_factory=list)
    pair_force_balance: float | None = None


class ReferenceGroup(BaseModel):
    """One group of a grouped split as assembled: its source (a stage, ``<study>/<stage>``,
    or its reference files), the source's frames it holds after the burn-in and the stride,
    the parent conformer it was sampled from, the chemical state of its reference
    calculation, the SHA-256 of its reference files, its weight and its role."""

    group: str
    role: SplitRole
    source: str
    frames: list[int]
    conformer: str = ""
    chemical_state: str = ""
    sha256: list[str]
    weight: float = 1.0


class DatasetSummary(Result):
    """A reference dataset assembled for force matching: the pooled reference and the
    trajectory it is index-aligned with, its frames split into contiguous training and
    held-out blocks, the hygiene it passed, the QM atoms' roles and the parent force field's
    errors on it before any fit.

    Under a grouped split the held-out block is the selection groups', which candidates are
    compared on; the final groups are written to a sealed reference and trajectory of their
    own (``sealed``: file -> SHA-256), on which nothing is computed while candidates are
    fitted."""

    result_type: Literal["reference_dataset"] = "reference_dataset"
    name: str
    reference: str
    trajectory: str
    topology: str
    coords: str
    selection: str
    index: str
    #: the coupled run's MM parameter file, whose interactions every classical rerun takes
    parameters: str
    frames: int
    training_frames: list[int]
    held_out_frames: list[int]
    #: frame -> weight, for the frames whose weight is not one (displaced windows)
    frame_weights: dict[str, float] = Field(default_factory=dict)
    hirshfeld_available: bool = False
    min_vacuum_bohr: float | None = None
    #: role -> the QM atoms (1-based topology ordinals) that play it
    roles: dict[str, list[int]] = Field(default_factory=dict)
    #: QM atoms that share a molecule and an atom type: candidates for one fitted charge
    equivalence_candidates: list[list[str]] = Field(default_factory=list)
    #: QM atom label -> covalent bonds from the nearest boundary atom, within four
    boundary_depth: dict[str, int] = Field(default_factory=dict)
    esp_relative_error: float | None = None
    field_relative_error: float | None = None
    training: ForceErrors | None = None
    held_out: ForceErrors | None = None
    #: the groups of a grouped split, in the order they were pooled; empty for an open split
    groups: list[ReferenceGroup] = Field(default_factory=list)
    #: how independent the groups of different roles are: separate sources, or separated
    #: blocks of one trajectory, whose candidate describes that sampled environment alone
    independence: Literal["independent_sources", "single_trajectory_blocks"] | None = None
    #: the final groups' sealed reference and trajectory -> their SHA-256
    sealed: dict[str, str] = Field(default_factory=dict)
    final_frames: int = 0

    def shown(self) -> dict:
        shown = self.model_dump(mode="json", exclude={"result_type", "training_frames",
                                                      "held_out_frames", "roles", "groups"},
                                exclude_none=True)
        shown["training_frames"] = len(self.training_frames)
        shown["held_out_frames"] = len(self.held_out_frames)
        shown["roles"] = {role: len(atoms) for role, atoms in self.roles.items()}
        if self.groups:
            shown["groups"] = {g.group: f"{g.role}, {len(g.frames)} frames"
                               for g in self.groups}
        return {"dataset": shown}


class FitSummary(Result):
    """One candidate revision of a topology's parameters: what it fitted, from which parent,
    the topology it wrote, and how it stands against the reference — electrostatics, force
    closure on the engine's own rerun, training and held-out force errors by group, the
    parameters it moved and, for repulsion, how well the data determine them."""

    result_type: Literal["fit_revision"] = "fit_revision"
    fit: str
    dataset: str
    stage: FitStage
    #: the revision it was fitted from; "" for the parent topology
    parent_fit: str = ""
    topology: str
    esp_relative_error: float | None = None
    field_relative_error: float | None = None
    #: RMS(dF_engine - dF_model) / RMS(dF_model) of the engine's rerun of the written
    #: topology against the optimizer's own force change; None for a charge fit, whose
    #: change the optimizer does not model as forces
    force_closure_error: float | None = None
    training: ForceErrors | None = None
    held_out: ForceErrors | None = None
    shifts: list[ParameterShift] = Field(default_factory=list)
    identifiability: IdentifiabilityReport | None = None
    #: the per-atom force residual vectors, as an atom vector manifest
    vectors: str = ""

    def shown(self) -> dict:
        shown = self.model_dump(mode="json", exclude={"result_type", "shifts"},
                                exclude_none=True)
        moved = sorted(self.shifts, key=lambda s: -abs(s.fitted - s.parent))
        shown["largest_shifts"] = [s.model_dump(mode="json") for s in moved[:8]]
        shown["shifts"] = len(self.shifts)
        return {"fit": shown}
