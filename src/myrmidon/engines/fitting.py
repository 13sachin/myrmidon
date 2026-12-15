"""The force-matching capability an engine offers: a reference dataset assembled and checked
before any fit, candidate parameter revisions of a topology fitted against it, and the one
selected revision frozen as a portable topology and scored beside the parent on the
dataset's sealed final groups.

The requests here are what engine-blind code asks; the results are typed in
``core/fitting.py`` so the ledger reads them back. Which program fits, and how its inputs are
written, is the engine's (``engines/mimic/``): nothing here names a file format.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import AliasChoices, BaseModel, Field, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.fitting import (
    DatasetSummary,
    FitStage,
    FitSummary,
    FrozenEvaluationSummary,
    SplitRole,
)
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext

if TYPE_CHECKING:
    from myrmidon.engines.registry import StageJob


#: what a force matcher's dataset and fit read besides their parameters, by the role it
#: records each under on its observation's inputs -> the kind of file it is, so the ledger
#: carries a fitted topology's descent to the system it was fitted on
READS = {"topology": "topology", "structure": "structure", "qm_selection": "qm_selection",
         "index": "index", "mdp": "mdp", "fm_reference": "fm_reference",
         "fm_dataset": "fm_dataset", "fm_trajectory": "fm_trajectory", "trajectory": "trajectory",
         "qm_log": "qm_log", "cpmd_input": "cpmd_input"}


class DatasetSource(BaseModel):
    """One coupled run's reference forces pooled into a dataset: a stage's collected run (of
    this study, or of another study of its project), or reference files with the
    trajectories written beside them, each pair one piece, the pieces in frame order (a
    frame scan writes one piece per frame). A stage source read from its run holds both its
    stage and its pieces."""

    stage: str = Field(default="", description="a coupled stage whose collected run wrote "
                       "reference forces; its references and trajectories are read from the run")
    study: str = Field(default="", description="another study of this project whose stage "
                       "the source is; unset, this study")
    references: list[str] = Field(default_factory=list, description="reference force files, "
                                  "where no stage names them")
    trajectories: list[str] = Field(default_factory=list, description="the trajectory written "
                                    "at the same steps as each reference, in the same order")
    logs: list[str] = Field(default_factory=list, description="the QM program's log of each "
                            "piece (its SCF convergence)")
    qm_input: str = Field(default="", description="the QM program's input the references "
                          "were run on (its cell, its constraints, its charge and "
                          "multiplicity)",
                          validation_alias=AliasChoices("qm_input", "cpmd_input"))
    burn_in_frames: int = Field(default=0, ge=0, description="leading frames discarded as "
                                "equilibration")
    end_frame: int | None = Field(default=None, ge=1, description="the frame the source ends "
                                  "before, which closes one block of a trajectory split into "
                                  "blocks; unset, its last")
    stride: int = Field(default=1, ge=1, description="every n-th frame after the burn-in")
    weight: float = Field(default=1.0, gt=0, description="weight of this source's frames in "
                          "the fit (a displaced single-point window below one)")
    held_out: bool = Field(default=False, description="all of this source's frames are "
                           "held out: an independent run the fit never sees")
    group: str = Field(default="", description="the group of the protocol's grouped split "
                       "(workflow.design.split) this source's frames belong to, whose role "
                       "they play")

    @model_validator(mode="after")
    def _names_one(self) -> DatasetSource:
        pieces = bool(self.references) and len(self.references) == len(self.trajectories)
        read = bool(self.stage) and not self.references and not self.trajectories
        if (not (pieces or read) or (self.study and not self.stage)
                or (self.logs and len(self.logs) != len(self.references))):
            raise ValueError("a source is a stage, or references each with its trajectory "
                             "(and log)")
        if self.group and self.held_out:
            raise ValueError("a grouped source plays its group's role: held_out is an open "
                             "split's")
        return self

    def label(self) -> str:
        """Where its references come from: ``[<study>/]<stage>``, or the files."""
        if self.stage:
            return f"{self.study}/{self.stage}" if self.study else self.stage
        return ", ".join(self.references)

    def window(self) -> tuple[int, float]:
        """The source's frames it pools, as [first, end)."""
        return self.burn_in_frames, self.end_frame or math.inf


class DatasetInputs(BaseModel):
    """A reference dataset: its sources on one system and QM region, and how its frames are
    split between training and held-out configurations."""

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$", description="the dataset's name, "
                      "which fits refer to")
    topology: str = Field(description="the parent topology the reference was run on")
    coords: str = Field(description="a structure of the system, in the topology's atom order")
    selection: str = Field(description="the QM region's selection file")
    index: str = Field(description="the index file holding the QM group")
    parameters: str = Field(default="", description="the coupled run's MM parameter file, "
                            "whose interactions the classical reruns take; unset, the first "
                            "stage source's")
    sources: list[DatasetSource] = Field(min_length=1)
    held_out_fraction: float | None = Field(default=None, gt=0, lt=1, description=(
        "the trailing fraction of each source's frames held out; unset, the method's"))
    target: list[str] = Field(default_factory=list, description=(
        "the molecules (topology moleculetype names) whose parameters are fitted; unset, every "
        "molecule of the QM region that is not solvent"))


class SplitGroup(BaseModel, extra="forbid"):
    """One group of reference configurations and the role it plays: fitted (``training``),
    the candidates compared on (``selection``) or held sealed until one candidate is frozen
    (``final``). Groups sampled from one parent conformer name it alike, and stay in one
    role."""

    role: SplitRole
    conformer: str = ""


class GroupedSplit(BaseModel, extra="forbid"):
    """The reference groups by name, each source of a dataset naming its group; blocks of
    one trajectory in two roles are at least ``block_separation_frames`` apart, which a
    split of one trajectory states."""

    groups: dict[str, SplitGroup] = Field(min_length=1)
    block_separation_frames: int = Field(default=0, ge=0)


class ReferenceState(BaseModel, extra="forbid"):
    """Net charge of the fitted molecules and spin multiplicity of the reference."""

    net_charge: int
    multiplicity: int = Field(default=1, ge=1)


class DatasetRequest(DatasetInputs):
    """The resolved inputs and the state and partition required by the protocol."""

    state: ReferenceState | None = None
    #: The molecules whose charge the state declares, where they differ from the fit's target.
    charge_targets: list[str] | None = Field(default=None, exclude_if=lambda v: v is None)
    split: GroupedSplit | None = None


class FitInputs(BaseModel):
    """One candidate revision fitted against a dataset: its stage, the revision it starts
    from, and the fit's settings over the method's."""

    dataset: str = Field(description="the dataset's name")
    stage: FitStage = Field(description="'charges': restrained electrostatic-potential "
                            "charges; 'bonded': bonds, angles and dihedrals; 'lj': "
                            "short-range repulsion of cloned atom types")
    parent_fit: str = Field(default="", description="the revision this one starts from "
                            "(fit_001.r0); unset, the parent topology")
    settings: dict[str, Any] = Field(default_factory=dict, description=(
        "fit settings over the method's defaults, by the fitting program's key names; null "
        "leaves a key to the program's own default"))
    grid: dict[str, list[float]] = Field(default_factory=dict, description=(
        "a charge fit's weights swept as a grid (wv, we, wh), the best taken"))
    advisory: bool = Field(default=False, description="keep a revision whose force closure "
                           "exceeds the method's bound, marked, instead of failing the fit")
    lj_atoms: list[int] = Field(default_factory=list, description=(
        "for 'lj': the atoms (1-based ordinals) whose Lennard-Jones parameters are fitted; "
        "their atom types are cloned unless the topology already holds them on clones"))
    objective: Literal["cartesian", "radial", "differential"] = Field(
        default="cartesian", description="for 'lj': every force component; the residual "
        "along the axis to the nearest fitted atom; or displaced windows minus their parent "
        "frame")
    mode: Literal["fit", "valley"] = Field(default="fit", description=(
        "for 'lj': a fit with identifiability and bootstrap, or one type's epsilon-optimal "
        "valley over sigma"))
    hold: list[Literal["sigma", "epsilon", "c6", "c12"]] = Field(
        default_factory=list, description="for 'lj': quantities held at the parent's value "
        "for every fitted type: the convention that resolves what the data leave flat")

    @model_validator(mode="after")
    def _lj_names_atoms(self) -> FitInputs:
        if (self.stage == "lj") != bool(self.lj_atoms):
            raise ValueError("lj_atoms names the atoms of an 'lj' fit, and only of one")
        return self


class FitRequest(FitInputs):
    """The fit with the contact radius supplied by the approved criteria, if any."""

    contact_shell_nm: float | None = Field(default=None, gt=0, exclude_if=lambda v: v is None)


class ForceMatcher(Protocol):
    """An engine's force matching: a dataset assembled and checked, then revisions fitted
    against it, each written into a directory of its own.

    ``assemble`` answers with a :class:`~myrmidon.core.fitting.DatasetSummary` as its
    observation's result, its sources held to the requested state and grouped split
    where stated; ``fit`` with a
    :class:`~myrmidon.core.fitting.FitSummary` holding
    the revision's ``force_closure_error`` and, for repulsion, its
    :class:`~myrmidon.core.fitting.IdentifiabilityReport`."""

    #: the engines its calls run
    requires: frozenset[str]
    #: the id of the method its bounds, defaults and rerun costs are read from
    method: str

    def reruns(self, request: FitInputs) -> int:
        """The classical reruns of every frame of its dataset a fit of ``request`` takes."""

    def assemble(self, ctx: ToolContext, request: DatasetRequest, directory: Path
                 ) -> Observation: ...

    def assemble_job(self, ctx: ToolContext, request: DatasetRequest, directory: Path,
                     resources: object) -> StageJob:
        """The same assembly as a job on ``resources``, its collector reading what it
        wrote."""

    def fit(self, ctx: ToolContext, request: FitRequest, dataset: DatasetSummary,
            parent: FitSummary | None, fit_id: str, directory: Path) -> Observation: ...

    def fit_job(self, ctx: ToolContext, request: FitRequest, dataset: DatasetSummary,
                parent: FitSummary | None, fit_id: str, directory: Path,
                resources: object) -> StageJob:
        """The same fit as a job on ``resources``, its collector reading what it wrote."""

    def freeze(self, ctx: ToolContext, topology: Path, directory: Path) -> list[ArtifactRef]:
        """A revision's topology staged in ``directory`` as a portable bundle, verified to
        stand alone: every file of it hashed, named from ``directory``, its topology
        first."""

    def evaluate(self, ctx: ToolContext, dataset: DatasetSummary,
                 frozen: FrozenEvaluationSummary, directory: Path) -> Observation:
        """The parent topology and the frozen candidate's scored on the dataset's sealed
        final groups, answering with ``frozen`` scored as its observation's result."""

    def evaluation_job(self, ctx: ToolContext, dataset: DatasetSummary,
                       frozen: FrozenEvaluationSummary, directory: Path,
                       resources: object) -> StageJob:
        """The same evaluation as a job on ``resources``, its collector reading what it
        wrote."""


def split_leaks(sources: list[DatasetSource], split: GroupedSplit,
                contents: list[set[str]]) -> tuple[list[str], bool]:
    """(how a grouped split lets configurations of one role into another, whether it splits
    one trajectory into blocks): sources whose reference files share content (by SHA-256,
    ``contents``) are one trajectory, whose frames two sources hold at most once, and whose
    blocks in two roles lie at least the split's ``block_separation_frames`` apart, which a
    split of one trajectory states; groups of one parent conformer stay in one role."""
    said, blocks = [], False
    groups = split.groups
    for i, a in enumerate(sources):
        for j, b in enumerate(sources[i + 1:], i + 1):
            if not contents[i] & contents[j]:
                continue
            (a0, a1), (b0, b1) = sorted([a.window(), b.window()])
            if b0 < a1:
                said.append(f"sources {i} and {j} ({a.label()}; {b.label()}) hold the same "
                            "reference frames")
            elif groups[a.group].role != groups[b.group].role:
                gap = b0 - a1
                if not split.block_separation_frames or gap < split.block_separation_frames:
                    said.append(f"sources {i} and {j} are blocks of one trajectory {gap:g} "
                                f"frames apart in {groups[a.group].role} and "
                                f"{groups[b.group].role}, under the "
                                f"{split.block_separation_frames} the split states")
                blocks = True
    named = sorted(groups.items())
    said += [f"groups {g} and {h} split conformer {x.conformer} between {x.role} and {y.role}"
             for n, (g, x) in enumerate(named) for h, y in named[n + 1:]
             if x.conformer and x.conformer == y.conformer and x.role != y.role]
    return said, blocks
