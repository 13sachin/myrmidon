"""The study spec of a ligand placement: the framework's fields (the receptor as a deposit or
a structure, the ligand by its residue name under ``system.states``, the model, conditions
and budget) with the placement's own sections. Every scientific parameter of the placement
is a field the spec states; no field here holds a default, the starting values are the
template's (``specs/ligand_placement.yaml`` in this package). The refinement and releases
sections may be left out of a study whose regime stops at assessment, which runs neither."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    model_validator,
)

from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.simulation import SimulationSpec, posix_path
from myrmidon.core.study_spec import Atom, StudySpec
from myrmidon.core.validation import Precondition

#: a candidate's name, as it names the candidate's stages
CandidateName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
FilePath = Annotated[str, Field(min_length=1)]
Positive = Annotated[float, Field(gt=0)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlacementDesign(_Section):
    """Which of two or more supplied placements of the ligand the maps support, if any: the
    candidates, each a file of the ligand's atoms in the maps' frame by the name its stages
    take, and the evidence regime the lead proposes at assessment and the researcher
    approves (``R1``-``R4``; ``R3`` and ``R4`` stop at assessment)."""

    kind: Literal["ligand_placement"]
    blinded: bool = Field(default=False, exclude_if=lambda value: not value)
    candidates: dict[CandidateName, FilePath] = Field(
        min_length=2, examples=[{"a": "a.pdb", "b": "b.pdb"}])
    regime: Literal["R1", "R2", "R3", "R4"] | None

    @model_validator(mode="after")
    def _distinct(self) -> PlacementDesign:
        files = [str(PurePosixPath(path)) for path in self.candidates.values()]
        if len(set(files)) != len(files):
            raise ValueError("each candidate is a file of its own")
        return self


class Maps(_Section):
    """The half-maps: the work map every candidate is placed and refined on, and the reserved
    one, withheld until evaluation records the scores. With no reserved map
    every score is labelled in-sample. Its resolution, where the researcher states it."""

    work: FilePath
    reserved: FilePath | None
    #: the map's resolution as the researcher reports it (Å), metadata reported beside the
    #: scores: it sets neither the model-density blur nor the regime
    experimental_resolution_a: Positive | None = None

    @model_validator(mode="after")
    def _apart(self) -> Maps:
        if self.reserved is not None and PurePosixPath(self.reserved) == PurePosixPath(self.work):
            raise ValueError("the reserved half-map is another file than the work map")
        return self


class SiteMask(_Section):
    """The common site mask: the candidates' union, padded by ``mask_padding_nm``; and the
    receptor atoms each frame's pocket is superposed on before the ligand's motion relative
    to it is measured (three or more distinct heavy atoms off one line; unstated, that
    motion is reported unavailable); the local resolution at the site, where the
    researcher states it."""

    mask_padding_nm: Positive
    #: optional: the starting spec states it only as a commented example
    alignment_atoms: list[Atom] | None = None
    #: the local resolution at the site (Å) as the researcher estimated it, metadata reported
    #: beside the scores: estimating it here would need both half-maps, opening the reserved
    #: one, and it sets neither the model-density blur nor the regime
    local_resolution_a: Positive | None = None


#: where the model-density blur comes from under the rule ``nyquist``
BLUR_SOURCE = "twice the work map's largest voxel spacing (nyquist)"


class Decoys(_Section):
    """The rigid decoys of each candidate in the site: its symmetry-distinct flips, rotations
    and translations, duplicates clustered below a symmetry-aware RMSD."""

    rotations_deg: list[Annotated[float, Field(gt=0, le=180)]]
    flips: bool
    translations_nm: list[Positive]
    cluster_rmsd_nm: Positive


class Refinement(_Section):
    """Each candidate's fixed-length refinement on the work map: its length, the
    density-guided force constant (kJ/mol), undecided until verified from an engine input,
    and whether the engine scales that force adaptively."""

    length_ns: Positive
    gpus: int = Field(default=0, ge=0, strict=True, exclude_if=lambda n: not n)
    force_constant: Positive | None
    adaptive_scaling: bool


class Releases(_Section):
    """The density-off releases of each refined candidate, each from a velocity seed of its
    own."""

    count: int = Field(ge=1)
    length_ns: Positive
    gpus: int = Field(default=0, ge=0, strict=True, exclude_if=lambda n: not n)


class Evaluation(_Section):
    """How the reserved map is read once: the scored window of each release (a fraction from
    its end), the resolution of every calculated map, the criterion the researcher states
    before the reserved map opens (``none``: the measurements are reported without one), and
    the retries a failed stage is allowed, priced in the ceiling."""

    frames: Annotated[float, Field(gt=0, le=1)]
    #: the resolution every calculated map is blurred to, Å, or the rule ``nyquist``: twice
    #: the work map's largest voxel spacing
    resolution_a: Literal["nyquist"] | Annotated[float, Field(gt=0)]
    #: reported as arithmetic over each pair of candidates' reserved-map scores
    #: (``evidence.CRITERIA``), ``none`` where the researcher states none; it decides
    #: nothing in the study. Undecided, it is asked before approval
    criterion: Literal["gap_exceeds_both_ranges", "none"] | None
    retry_allowance: int = Field(ge=0)


class Figures(_Section):
    """The overlay's contour: in map units, or in standard deviations of the map
    (``"1.5 sigma"``)."""

    contour: float | Annotated[str, Field(examples=["1 sigma"],
                                          pattern=r"^[0-9]*\.?[0-9]+ ?sigma$")] | None


class LigandPlacementSpec(StudySpec):
    """A ligand placement's spec: the receptor from a deposit or a structure, one ligand
    stated by its residue name and built from the candidates, never kept from the deposit."""

    design: PlacementDesign
    maps: Maps = Field(examples=[{"work": "work.map", "reserved": "reserved.map"}])
    site: SiteMask
    decoys: Decoys
    #: needed once the regime simulates the candidates (``compile.problems``); left out of a
    #: study that stops at assessment
    refinement: Refinement | None = None
    releases: Releases | None = None
    evaluation: Evaluation
    figures: Figures

    @model_validator(mode="after")
    def _placed(self) -> LigandPlacementSpec:
        system = self.system
        if system.source.files:
            raise ValueError("system.source: a ligand placement builds its receptor from a "
                             "deposit or a structure, each candidate placed in it")
        if system.keep is not None and system.keep.ligands:
            raise ValueError("system.keep.ligands: the placed ligand is built from the "
                             "candidates")
        ligands = [key for key, state in system.states.items() if state.ligand]
        if len(ligands) != 1 or ":" in ligands[0]:
            raise ValueError("system.states: a ligand placement states one ligand, by its "
                             "residue name (smiles or itp)")
        return self

    def input_files(self):
        yield from super().input_files()
        yield from self.design.candidates.values()
        yield self.maps.work

    def reserved_inputs(self) -> dict[str, str]:
        return {"maps.reserved": self.maps.reserved} if self.maps.reserved else {}

    def readings(self) -> dict:
        """The three resolutions a placement reports, each labelled for what it is: the
        model-density blur every calculated map is computed at (``evaluation.resolution_a``)
        with its source, and the researcher's experimental and local resolutions, which
        change neither the blur nor the regime."""
        blur = self.evaluation.resolution_a
        out = {"evaluation.resolution_a": (
            blur, "model-density blur (Å): " + (BLUR_SOURCE if blur == "nyquist"
                                                else "stated by the researcher"), False)}
        for path, value, what in (
                ("maps.experimental_resolution_a", self.maps.experimental_resolution_a,
                 "experimental resolution (Å)"),
                ("site.local_resolution_a", self.site.local_resolution_a,
                 "local resolution at the site (Å)")):
            if value is not None:
                out[path] = (value, f"{what}, researcher-supplied metadata; it changes "
                             "neither the model-density blur nor the regime", False)
        return out

    @property
    def ligand(self) -> str:
        """The placed ligand's residue name."""
        return next(key for key, state in self.system.states.items() if state.ligand)


SPEC = LigandPlacementSpec

#: the regimes whose study stops at assessment: the map supports at most the site, so no
#: candidate is refined or released
SITE_ONLY = ("R3", "R4")

#: where each field the template leaves undecided stops the study, and what to ask: none
#: holds the build, the assessment or the rigid placement, which cost nothing
BLOCKS = {
    "design.regime": ("approval", "Which evidence regime (R1-R4) does the assessment "
                      "support? Set design.regime."),
    "refinement.force_constant": ("approval", "Which density-guided force constant "
                                  "(kJ/mol), verified from an engine input, does every "
                                  "refinement run? Set refinement.force_constant."),
    "evaluation.criterion": ("approval", "Which criterion, stated before the reserved map "
                             "opens, are its scores read against: gap_exceeds_both_ranges, "
                             "or none? Set evaluation.criterion."),
    "figures.contour": ("overlay", "At which contour is the overlay drawn? Set "
                        "figures.contour."),
}


def undecided(spec: LigandPlacementSpec, at: str | None = None) -> list[str]:
    """The placement's fields nobody has chosen (the regime, until assessment proposes it
    and the researcher approves it; the force constant, until it is verified from an
    engine input, which a site-only regime never needs, refining nothing; the criterion the
    reserved-map scores are read against, which a site-only regime or a study without a
    reserved map never reads; the overlay's contour), or those of them that stop the study
    ``at`` one point of ``BLOCKS``."""
    held = {"design.regime": spec.design.regime,
            "refinement.force_constant": spec.refinement.force_constant
            if spec.design.regime not in SITE_ONLY and spec.refinement is not None else 0.0,
            "evaluation.criterion": spec.evaluation.criterion
            if spec.design.regime not in SITE_ONLY and spec.maps.reserved else "none",
            "figures.contour": spec.figures.contour}
    return [name for name, value in held.items()
            if value is None and at in (None, BLOCKS[name][0])]


def questions(spec: LigandPlacementSpec, at: str) -> list[str]:
    """What to ask the researcher of each field undecided that stops the study ``at``: the
    regime alone while it is undecided, which decides whether the others are needed."""
    return [BLOCKS[name][1] for name in undecided(spec, at)
            if spec.design.regime is not None or name == "design.regime"]


# --- the design its protocol states ---------------------------------------------------------


def _unset(value: Any) -> bool:
    return value is None or value in ({}, [])


class PoseCandidate(_Section):
    """One supplied ligand pose: the stages that prepare it (``prepare``, in order), the
    density-guided stage that refines it into the map (``refine``) and the unrestrained
    continuations from it with the density forces off that release it (``release``), each
    an independent start."""

    prepare: list[str] = Field(default_factory=list, exclude_if=_unset)
    refine: str = Field(min_length=1)
    release: list[str] = Field(min_length=1)

    def upstream(self, stage: str) -> list[str]:
        """The stages of this candidate a stage of it continues from, in order."""
        chain = [*self.prepare, self.refine]
        return chain if stage in self.release else chain[:chain.index(stage)] \
            if stage in chain else []


#: what each stage of a candidate stands at, from its latest run's state (``collected``,
#: ``failed``, ``live`` for one submitted and not yet collected, None for none): ``waiting``
#: and ``running`` are not terminal, ``missing`` is a stage a failure before it left unrun
STAGE_TERMINAL = {"collected": "completed", "failed": "failed", "live": "running"}


class CryoEMPoseDesign(_Section):
    """The candidate placements of one ligand against a cryo-EM map, stated before any
    candidate is refined: the ligand and the pocket atoms (selections, where a protocol
    names them), each candidate's stages, and the maps: two independent half-maps, every
    candidate refined against the work map and the reserved one opened after evaluation,
    or the full map alone, whose scores are in-sample. How
    the candidates are judged is the evaluation block its workflow freezes at approval."""

    ligand: str = Field(default="", exclude_if=_unset)
    pocket: str = Field(default="", exclude_if=_unset)
    candidates: dict[str, PoseCandidate] = Field(min_length=2)
    maps: Literal["half_maps", "full_map"]
    work_map: Annotated[str, BeforeValidator(posix_path)] = Field(min_length=1)
    reserved_map: Annotated[str, BeforeValidator(posix_path)] = ""

    @model_validator(mode="after")
    def _maps(self) -> CryoEMPoseDesign:
        said = []
        if (self.maps == "half_maps") != bool(self.reserved_map):
            said.append("half_maps name a reserved_map; a full_map names none")
        elif self.reserved_map == self.work_map:
            said.append("the reserved half-map is another file than the work map")
        stages = self.stages()
        if len(set(stages)) != len(stages):
            said.append("each candidate's stages are its own, each named once")
        if said:
            raise ValueError("cryoem_pose: " + "; ".join(said))
        return self

    def stages(self) -> list[str]:
        """Every candidate's preparation, refinement and release stages, in the order
        stated."""
        return [name for c in self.candidates.values()
                for name in (*c.prepare, c.refine, *c.release)]

    def terminal(self, states: dict[str, str | None]) -> dict[str, dict]:
        """Each candidate's status and each of its stages' (``STAGE_TERMINAL``), from the
        state of each stage's latest run: a stage with no run is ``missing`` where a stage
        it continues from failed, else ``waiting``. A candidate is ``running`` while a
        stage of it runs or waits, else ``completed`` where every stage completed and
        ``failed`` where one failed; a failure is kept, never dropped."""
        out = {}
        for name, candidate in self.candidates.items():
            held = {}
            for stage in (*candidate.prepare, candidate.refine, *candidate.release):
                state = states.get(stage)
                broken = any(states.get(up) == "failed" for up in candidate.upstream(stage))
                held[stage] = STAGE_TERMINAL.get(state or "", "missing" if broken else
                                                 "waiting")
            status = ("running" if {"running", "waiting"} & set(held.values()) else
                      "completed" if set(held.values()) == {"completed"} else "failed")
            out[name] = {"status": status, "stages": held}
        return out


#: reads the design a placement study's protocol states (``SimulationSpec.workflow``)
DESIGN = TypeAdapter(CryoEMPoseDesign)


def design_problems(design: CryoEMPoseDesign, protocol: SimulationSpec) -> list[str]:
    """What a pose screen's candidates ask of the stage graph: each stage there, each
    release continuing from its candidate's refinement and holding no atom in place."""
    names = {stage.name for stage in protocol.stages}
    said = [f"cryoem_pose: {stage!r} is no stage" for stage in design.stages()
            if stage not in names]
    for name, candidate in design.candidates.items() if not said else ():
        for release in candidate.release:
            came = protocol.starts_from(release)
            if came is None or came.name != candidate.refine:
                said.append(f"cryoem_pose: candidate {name}'s release {release} starts "
                            f"from its refinement {candidate.refine}")
            if protocol.stage(release).restraints:
                said.append(f"cryoem_pose: candidate {name}'s release {release} holds "
                            "atoms in place; a release restrains nothing")
    return said


def design_lines(protocol: SimulationSpec, pad: str) -> tuple[list[str], list[dict]]:
    """The pose screen as an approval shows it: the maps and what each is used for, and each
    candidate's stages."""
    design = protocol.workflow.design
    return [
        f"{pad}candidate placements: {len(design.candidates)}, "
        + (f"refined on {design.work_map}, the reserved half-map {design.reserved_map} "
           "withheld until the release scores are recorded"
           if design.maps == "half_maps" else
           f"refined and scored on the full map {design.work_map} (an in-sample fit)"),
        *(f"{pad}  {name}: " + ", ".join([*c.prepare, c.refine]) + ", then density off in "
          + ", ".join(c.release) for name, c in design.candidates.items())], []


def design_frozen(existing: SimulationSpec | dict, spec: SimulationSpec, ran: set[str],
                  events: tuple[ProvenanceEvent, ...]) -> tuple[list[Precondition], None]:
    """What refuses a change to the pose screen the study holds: once a run of any
    candidate's stage is submitted (``ran``), its candidates, maps, mask and tolerances
    stand (LIGAND_PLACEMENT_DESIGN_FROZEN), so no candidate is dropped and no tolerance chosen
    after an outcome is seen."""
    if isinstance(existing, dict):
        return [], None
    old, new = existing.workflow.design, spec.workflow.design if spec.workflow else None
    if old == new or not ran & set(old.stages()):
        return [], None
    changed = [k for k in type(old).model_fields
               if not isinstance(new, type(old)) or getattr(new, k) != getattr(old, k)]
    return [Precondition(
        id=f"{existing.workflow.kind.upper()}_DESIGN_FROZEN", needs=["cryoem_pose"],
        message=f"a candidate pose's stage was submitted under the pose screen, and this write "
        f"changes its {', '.join(changed)}: what a screen is judged by is stated before any "
        "pose is refined",
        suggestion="protocol_write with cryoem_pose as the study holds it (leave it out to "
        "keep it); another screen is a study of its own",
        details={"reason": "design_changed", "fields": changed})], None
