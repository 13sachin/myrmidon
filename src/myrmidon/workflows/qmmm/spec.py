"""The QM/MM study's spec: the framework's fields with its design, one schema whose two shapes
are a single-state study and a comparison. Its design names the arms it compares, the
contrasts between them and the measurement the answer is read from; with no arms, it names
the one chemical state studied and, where the QM region is a site, that site."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from myrmidon.core.simulation import ReactionRoleSpec, SimulationSpec
from myrmidon.core.study_spec import Atom, BranchName, Label, State, Stated, StudySpec


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Region(_Spec):
    """The QM region, always as an explicit list: residues, ligands, crystal waters and
    hetero groups by their deposited labels, its charge and spin multiplicity, and where a
    residue is cut (``sidechain``: at its C-alpha to C-beta bond, the C-alpha the capped
    boundary atom)."""

    residues: list[Label] = Field(default_factory=list)
    ligands: list[Label] = Field(default_factory=list)
    waters: list[Label] = Field(default_factory=list)
    hetero: list[Label] = Field(default_factory=list)
    cuts: Literal["sidechain"] | None = None
    #: the region's total charge; unset, derived from the topology and the states stated
    charge: int | None = None
    multiplicity: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _some(self) -> Region:
        if not (self.residues or self.ligands or self.waters or self.hetero):
            raise ValueError("a QM region names at least one residue, ligand, water or hetero "
                             "group")
        if self.residues and self.cuts is None:
            raise ValueError("a region holding residues states where they are cut (cuts)")
        return self


class Pseudopotential(_Spec):
    """An element's pseudopotential file, as installed, and the angular channels it runs."""

    file: str = Field(min_length=1)
    lmax: Literal["S", "P", "D", "F"]


class Method(_Spec):
    """The QM method of a coupled design: a published preset (knowledge/methods), its
    plane-wave cutoff where it differs, a pseudopotential file per element the preset does
    not cover, and the region."""

    preset: str = Field(min_length=1)
    cutoff_ry: float | None = Field(default=None, gt=0)
    pseudopotentials: dict[str, Pseudopotential] = Field(default_factory=dict)
    region: Region = Field(examples=[{"ligands": ["A:LIG1"]}])


class Classical(_Spec):
    """The classical sampling's lengths in ps: the equilibration, which holds nothing in
    place, and before it the two phases that hold the protein's heavy atoms where they
    start, at constant volume (``restrained_nvt_ps``) and then at constant pressure
    (``restrained_npt_ps``); a phase not stated keeps the protocol's length."""

    equilibration_ps: float = Field(gt=0)
    restrained_nvt_ps: float | None = Field(default=None, gt=0)
    restrained_npt_ps: float | None = Field(default=None, gt=0)
    #: the classical arm's production, for a classical baseline
    production_ps: float | None = Field(default=None, gt=0)
    timestep_fs: float | None = Field(default=None, gt=0)


class StageLength(_Spec):
    """What a coupled stage's setting states: its length, in steps or in simulated time (one
    of them), and for an annealing stage the factor its velocities are scaled by a step
    (``annealing_factor``), each kept at the protocol's where not stated."""

    steps: int | None = Field(default=None, ge=1)
    duration_ps: float | None = Field(default=None, gt=0)
    annealing_factor: float | None = Field(default=None, gt=0, lt=1)

    @model_validator(mode="after")
    def _one(self) -> StageLength:
        if self.steps is not None and self.duration_ps is not None:
            raise ValueError("give one of steps or duration_ps")
        if not self.model_fields_set:
            raise ValueError("give steps, duration_ps or annealing_factor")
        return self


class Coupled(_Spec):
    production_ps: float = Field(gt=0)
    timestep_fs: float | None = Field(default=None, gt=0)
    #: frames of the coupled production whose QM/MM forces a reference calculation writes,
    #: spread evenly over it, for a later force-matching calibration
    reference_frames: int | None = Field(default=None, ge=1)
    #: the length of each coupled stage before the production, by the protocol's name for
    #: it (``anneal``, ``nve_check``), and an annealing stage's factor; what is not stated
    #: keeps the protocol's
    stages: dict[str, StageLength] = Field(default_factory=dict)


class Sampling(_Spec):
    """Lengths in ps; each stage's step count is derived from its length and its step."""

    #: the published sequence the study starts from, its stages and checks; unstated, the
    #: workflow's own
    protocol: str | None = Field(default=None, min_length=1, exclude_if=lambda v: v is None)
    classical: Classical | None = None
    coupled: Coupled | None = None


class Site(_Spec):
    metal: Label | None = None
    ligand: Label | None = None
    residues: list[Label] = Field(min_length=1)


class Roles(_Spec):
    """The atoms a reaction at the site moves between: its donor and acceptor, and for a
    proton or hydride transfer the atom transferred."""

    kind: Literal["hydride_transfer", "proton_transfer", "nucleophilic_attack"]
    donor: Atom
    acceptor: Atom
    proton: Atom | None = None


class Arm(_Spec):
    """One chemical state of a comparison: the states it sets over the system's."""

    states: dict[Stated, State] = Field(min_length=1, examples=[{"A:ASP57": {"form": "ASP"}}])


class Contrast(_Spec):
    """One contrast of a chemical-state comparison: the arm pair it takes
    (``<arm>_minus_<arm>``), the hypothesis it tests and the explanation that competes with
    it, the sign expected of it and the smallest effect that matters."""

    contrast: str = Field(min_length=1)
    hypothesis: str
    competing_explanation: str
    expected_sign: Literal["positive", "negative"] | None = None
    meaningful_effect: float | None = Field(default=None, gt=0)


#: the arms a classical baseline compares: the coupled Hamiltonian and the classical one
BASELINE_ARMS = ("qmmm", "mm")


class QMMMDesign(_Spec):
    """What the study is designed to answer, read from the measurement ``primary`` (a name
    under ``measure``): with no arms, one chemical state, of a site where one is named; with
    arms, the contrast between two of them (``mode``): the coupled Hamiltonian against the
    classical one on the same system (``classical_baseline``), or two chemical states of the
    system (``chemical_state``), each sampled from ``starts`` independent starts, a further start
    left to the agent to add when the first leaves the contrast unclear
    (``allow_followup_start``). A chemical-state comparison stated as ``kind: qmmm`` may state
    several contrasts (``contrasts``) in place of its own ``contrast``, ``hypothesis``,
    ``competing_explanation``, ``expected_sign`` and ``meaningful_effect``; the study's
    result is read from the first."""

    kind: Literal["qmmm"]
    primary: str
    state: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    site: Site | None = None
    roles: Roles | None = None
    mode: Literal["classical_baseline", "chemical_state"] | None = None
    arms: list[BranchName] | dict[BranchName, Arm] | None = None
    contrast: str = ""
    expected_sign: Literal["positive", "negative"] | None = None
    meaningful_effect: float | None = Field(default=None, gt=0)
    starts: int = Field(default=1, ge=1)
    allow_followup_start: bool = True
    hypothesis: str = ""
    competing_explanation: str = ""
    contrasts: list[Contrast] | None = Field(
        default=None, min_length=1, exclude_if=lambda v: v is None,
        description="The contrasts between the arms: each is measured and shown to the referee, "
                    "and the study's result is read from the first one listed.")

    @property
    def compares(self) -> bool:
        """Whether the design compares arms (a comparison) rather than studying one state."""
        return self.arms is not None

    @model_validator(mode="after")
    def _of_shape(self) -> QMMMDesign:
        compared = {"mode", "arms", "contrast", "expected_sign", "meaningful_effect", "starts",
                    "allow_followup_start", "hypothesis",
                    "competing_explanation", "contrasts"} & self.model_fields_set
        if self.arms is None:
            if self.state is None:
                raise ValueError("a design of one state names its state")
            if compared:
                raise ValueError(f"a site design compares nothing: {', '.join(sorted(compared))}")
            return self
        if self.mode is None:
            raise ValueError("a comparison states its mode and its arms")
        if self.contrasts is not None:
            return self._of_contrasts()
        if not (self.hypothesis.strip() and self.competing_explanation.strip()):
            raise ValueError("a comparison states its hypothesis and the competing explanation")
        names = list(self.arms)
        if self.mode == "classical_baseline" and (
                not isinstance(self.arms, list) or sorted(names) != sorted(BASELINE_ARMS)
                or len(names) != 2):
            raise ValueError("a classical baseline's arms are qmmm and mm")
        if self.mode == "chemical_state" and (not isinstance(self.arms, dict) or len(names) < 2):
            raise ValueError("a chemical-state comparison states two or more arms, each by "
                             "its states")
        if self.mode == "chemical_state" and len({json.dumps(arm.model_dump(
                mode="json", exclude_unset=True), sort_keys=True)
                for arm in self.arms.values()}) < len(names):
            raise ValueError("two arms state the same chemical state")
        if self.contrast and self.contrast_arms() is None:
            raise ValueError(f"contrast {self.contrast!r} is no '<arm>_minus_<arm>' of two "
                             f"arms of {', '.join(names)}")
        return self

    def _of_contrasts(self) -> QMMMDesign:
        """Several contrasts: of a chemical-state comparison stated as kind qmmm, in place of
        the design's own contrast fields, each over two distinct arms of it with its
        hypothesis and competing explanation."""
        if self.mode != "chemical_state":
            raise ValueError("contrasts are stated by a chemical-state comparison of kind qmmm")
        own = {"contrast", "hypothesis", "competing_explanation", "expected_sign",
               "meaningful_effect"} & self.model_fields_set
        if own:
            raise ValueError(f"contrasts are stated in place of {', '.join(sorted(own))}")
        names = ", ".join(self.arms)
        for n, held in enumerate(self.contrasts):
            if self.contrast_arms(held.contrast) is None:
                raise ValueError(f"contrasts[{n}]: {held.contrast!r} is no "
                                 f"'<arm>_minus_<arm>' of two arms of {names}")
            if not (held.hypothesis.strip() and held.competing_explanation.strip()):
                raise ValueError(f"contrasts[{n}]: a contrast states its hypothesis and the "
                                 "competing explanation")
        if len({frozenset(self.contrast_arms(held.contrast)) for held in self.contrasts}) \
                < len(self.contrasts):
            raise ValueError("two contrasts take the same arm pair, in either order")
        return self

    def contrast_arms(self, contrast: str | None = None) -> tuple[str, str] | None:
        """The two arms a contrast (the design's own where none is given) takes, minuend
        first: the first arm minus the second where none is stated."""
        names = list(self.arms or [])
        contrast = self.contrast if contrast is None else contrast
        if not contrast:
            return (names[0], names[1]) if len(names) >= 2 else None
        for first in names:
            second = contrast.removeprefix(f"{first}_minus_")
            if second != contrast and second in names and second != first:
                return first, second
        return None

    def all_contrasts(self) -> list[Contrast]:
        """The contrasts the comparison measures, the one its result is read from first: those
        stated, else one from the design's own contrast fields."""
        if self.contrasts is not None:
            return self.contrasts
        return [Contrast(contrast="_minus_".join(self.contrast_arms()),
                         hypothesis=self.hypothesis,
                         competing_explanation=self.competing_explanation,
                         expected_sign=self.expected_sign,
                         meaningful_effect=self.meaningful_effect)]


ARGUED = {"hypothesis": True, "competing_explanation": True}


class QMMMSpec(StudySpec):
    """A QM/MM study's spec: the framework's fields with the QM/MM design."""

    prose = {**StudySpec.prose, "design": {**ARGUED, "contrasts": {"__all__": ARGUED}}}

    design: QMMMDesign = Field(examples=[{"kind": "qmmm", "primary": "bond", "state": "a"}])
    method: Method | None = None
    sampling: Sampling | None = None

    @model_validator(mode="after")
    def _measured(self) -> QMMMSpec:
        """What the design asks of the measurements: its primary one defined, and pairs per
        arm only of the arms of a chemical-state comparison, for each of them."""
        if self.design.primary not in self.measure:
            raise ValueError(f"design.primary: {self.design.primary!r} is no measure the "
                             "spec defines")
        arms = list(self.design.arms or [])
        for name, measure in self.measure.items():
            stray = sorted(set(measure.arm_pairs) - set(arms))
            if measure.arm_pairs and (self.design.mode != "chemical_state" or stray):
                raise ValueError(f"measure.{name}.arm_pairs: pairs per arm are of the arms of a "
                                 "chemical-state comparison"
                                 + (f"; {', '.join(stray)} is none" if stray else ""))
            if measure.arm_pairs and not measure.pairs and set(measure.arm_pairs) != set(arms):
                raise ValueError(f"measure.{name}: states no pairs for arm "
                                 f"{', '.join(sorted(set(arms) - set(measure.arm_pairs)))}")
        contrasted = [name for name, measure in self.measure.items()
                      if measure.over == "each_arm"]
        for held in self.design.all_contrasts()[1:] if self.design.compares else ():
            for name in contrasted:
                if f"{name}_{held.contrast}" in contrasted:
                    raise ValueError(
                        f"measure.{name}_{held.contrast}: this name is also the one the "
                        f"contrast {held.contrast} of measure {name} is reported under; "
                        "rename the measurement")
        return self

    def input_files(self):
        yield from super().input_files()
        if isinstance(self.design.arms, dict):
            for arm in self.design.arms.values():
                for state in arm.states.values():
                    yield from filter(None, (state.itp, state.gro))

    def _inferred_contrast(self) -> tuple[str, str] | None:
        """The arm pair of a comparison that states no contrast, minuend first: the first arm
        minus the second, in the order the arms are listed; None where a contrast is stated."""
        design = self.design
        if not design.compares or design.contrasts is not None or design.contrast:
            return None
        return design.contrast_arms()

    def scientific_payload(self) -> dict[str, Any]:
        """The framework's payload with a contrast inferred from the order of the arms stated
        as the pair it resolves to: the arms a mapping lists are sorted by name in the digest,
        so reversing them changes the identity only through the contrast, and a spec stating
        that contrast digests as one that leaves it to the order."""
        body = super().scientific_payload()
        pair = self._inferred_contrast()
        if pair is not None:
            body["design"]["contrast"] = "_minus_".join(pair)
        return body

    def readings(self) -> dict[str, tuple[Any, str, bool]]:
        """Each contrast of a comparison as the subtraction it is, of the primary measurement:
        A minus B of +1 means A exceeds B by one unit, and whether the contrast is stated or
        inferred from the order of the arms."""
        design = self.design
        if not design.compares:
            return {}
        inferred = self._inferred_contrast() is not None
        held = ([("design.contrast", design.all_contrasts()[0])] if design.contrasts is None
                else [(f"design.contrasts.{n}.contrast", c)
                      for n, c in enumerate(design.contrasts)])
        out = {}
        for path, contrast in held:
            first, second = design.contrast_arms(contrast.contrast)
            out[path] = (contrast.contrast,
                         f"{first} minus {second} of {design.primary}: +1 means {first} exceeds "
                         f"{second} by one unit"
                         + ("; inferred: the first arm listed minus the second" if inferred
                            else ""), inferred)
        return out


SPEC = QMMMSpec


def undecided(spec: QMMMSpec) -> list[str]:
    """The QM/MM fields nobody has chosen that the design needs before it can be approved:
    the classical and the coupled sampling, the method, and a classical baseline's classical
    production."""
    out = []
    if spec.sampling is None or spec.sampling.classical is None:
        out.append("sampling.classical")
    if spec.method is None:
        out.append("method")
    if spec.sampling is None or spec.sampling.coupled is None:
        out.append("sampling.coupled")
    if spec.design.mode == "classical_baseline" and (
            spec.sampling is None or spec.sampling.classical is None
            or spec.sampling.classical.production_ps is None):
        out.append("sampling.classical.production_ps")
    return out


# --- the design its protocol states ---------------------------------------------------------


class MatchedStartSpec(_Spec):
    """One starting configuration every arm of a comparison is run from: the stage each arm
    samples from it and how independent it is of the other starts."""

    id: str = Field(min_length=1)
    independence: Literal["independent_conformer", "velocity_seed", "shared_start"]
    #: arm -> the stage that samples it from this start
    stages: dict[str, str]
    #: the allowed follow-up this start is taken under, which a start added once the
    #: comparison's runs had begun states; "" for a start of the design as first run
    followup: str = ""


class FollowupSpec(_Spec):
    """One follow-up a comparison may take once its first runs are read: its name and
    the result that calls for it."""

    id: str = Field(min_length=1)
    trigger: str = Field(min_length=1)


class ComparisonSpec(_Spec):
    """A comparison between arms of one study, stated before it is run: the hypothesis and
    the explanation that competes with it, the observable each arm is measured by, the
    reacting atoms, the arms, the matched starts each arm is run from, the contrast taken
    between two arms (``<arm>_minus_<arm>``; unset, the first arm minus the second), the
    sign expected of it, the smallest effect that matters and the follow-ups it may take."""

    hypothesis: str = Field(min_length=1)
    competing_explanation: str = Field(min_length=1)
    #: the measurement each arm is read by: over an arm's stage of a start, a deliverable
    #: or recorded measurement named ``<observable>`` or ``<observable>_<arm>_<start>``
    observable: str = Field(min_length=1)
    roles: ReactionRoleSpec | None = None
    arms: list[str] = Field(min_length=2)
    contrast: str = ""
    matched_starts: list[MatchedStartSpec] = Field(min_length=1)
    #: the sign expected of the contrast, stated before any arm runs
    expected_sign: Literal["positive", "negative"] | None = None
    meaningful_effect: float | None = Field(default=None, gt=0)
    allowed_followups: list[FollowupSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _design(self) -> ComparisonSpec:
        said = []
        if len(set(self.arms)) != len(self.arms):
            said.append("each arm is named once")
        self.contrast = self.contrast or f"{self.arms[0]}_minus_{self.arms[1]}"
        if self.contrast_arms() is None:
            said.append(f"contrast {self.contrast!r} is <arm>_minus_<arm> over two of "
                        f"{', '.join(self.arms)}")
        ids = [start.id for start in self.matched_starts]
        if len(set(ids)) != len(ids):
            said.append("each matched start is named once")
        followups = {f.id for f in self.allowed_followups}
        for start in self.matched_starts:
            if set(start.stages) != set(self.arms):
                said.append(f"matched start {start.id} names a stage for each arm "
                            f"({', '.join(self.arms)}), not for "
                            f"{', '.join(start.stages) or 'none'}")
            elif len(set(start.stages.values())) != len(start.stages):
                said.append(f"matched start {start.id} runs two arms on one stage")
            if start.followup and start.followup not in followups:
                said.append(f"matched start {start.id} is of follow-up {start.followup!r}, "
                            "which the comparison does not allow")
        if said:
            raise ValueError("comparison: " + "; ".join(said))
        return self

    def contrast_arms(self) -> tuple[str, str] | None:
        """The two arms the contrast is taken between, the first minus the second; None
        where it names no two of the comparison's arms."""
        return next(((a, b) for a in self.arms for b in self.arms
                     if a != b and self.contrast == f"{a}_minus_{b}"), None)


class NamedComparisons(_Spec):
    """Comparisons whose measurements are bound by name, without a primary binding."""

    kind: Literal["comparison"]
    comparisons: dict[str, ComparisonSpec]


class PrimaryBinding(_Spec):
    """Where a design's primary observable is measured: a deliverable the protocol
    declares, the stage whose run it is measured over, the quantity of it that is read and
    that quantity's unit. ``quantity`` unset is the one quantity the deliverable states; a
    measurement a script records states its quantity here."""

    stage: str = Field(min_length=1)
    deliverable: str = Field(min_length=1)
    quantity: str = ""
    unit: str = ""


class SingleStateDesign(_Spec):
    """One chemical state characterized by itself: its label, the production stages that
    sample it, the primary deliverables measured over each, and the reacting atoms where
    the question names a reaction. It draws no comparison."""

    kind: Literal["single_state"]
    state: str = Field(min_length=1)
    production: list[str] = Field(min_length=1)
    primary: list[PrimaryBinding] = Field(min_length=1)
    roles: ReactionRoleSpec | None = None


class ComparisonDesign(_Spec):
    """A signed effect between two arms of a comparison the protocol states: two chemical
    states both sampled with the coupled Hamiltonian (``chemical_state_comparison``), or
    one state sampled with the coupled and with the classical Hamiltonian
    (``classical_baseline_comparison``). Each matched start binds each arm to the
    deliverable its primary observable is measured by; the sign expected of the contrast
    and the smallest effect that matters are stated before any arm runs."""

    kind: Literal["chemical_state_comparison", "classical_baseline_comparison"]
    comparisons: dict[str, ComparisonSpec] = Field(default_factory=dict)
    #: the protocol comparison whose arms, matched starts and contrast this design measures
    comparison: str = Field(min_length=1)
    #: matched start -> arm -> where that arm's primary observable is measured
    bindings: dict[str, dict[str, PrimaryBinding]]
    expected_sign: Literal["positive", "negative"] | None = None
    meaningful_effect: float | None = Field(default=None, gt=0)


#: the evidence design a guided active-site study selects, by its ``kind``
ActiveSiteDesign = Annotated[SingleStateDesign | ComparisonDesign | NamedComparisons,
                             Field(discriminator="kind")]

#: reads the design a QM/MM study's protocol states (``SimulationSpec.workflow``)
DESIGN = TypeAdapter(ActiveSiteDesign)


def _binding_lines(design: SingleStateDesign | ComparisonDesign, pad: str) -> list[str]:
    """The design as an approval shows it: its kind, the state or the comparison it
    answers by, and each primary measurement with the stage it is read over."""
    cells = ([("", b) for b in design.primary] if design.kind == "single_state" else
             [(f"{start} {arm}: ", b) for start, arms in design.bindings.items()
              for arm, b in arms.items()])
    return [
        f"{pad}design: {design.kind.replace('_', ' ')} of "
        + (design.state if design.kind == "single_state" else design.comparison)
        + "".join(f", {word} {value}" for word, value in (
            ("production", ", ".join(getattr(design, "production", []))),
            ("expected sign", getattr(design, "expected_sign", None)),
            ("smallest effect that matters", getattr(design, "meaningful_effect", None)))
            if value),
        *(f"{pad}  {where}{b.deliverable}" + (f" [{b.quantity}]" if b.quantity else "")
          + f" over {b.stage}" + (f" ({b.unit})" if b.unit else "") for where, b in cells)]


def design_problems(design: ActiveSiteDesign, protocol: SimulationSpec) -> list[str]:
    """Every matched stage must belong to this protocol."""
    return [f"comparison {cid}: matched start {start.id} runs arm {arm} on "
            f"{stage!r}, which is no stage"
            for cid, comp in getattr(design, "comparisons", {}).items()
            for start in comp.matched_starts for arm, stage in start.stages.items()
            if protocol.stage(stage) is None]


def comparison_facts(spec: SimulationSpec) -> list[dict]:
    """What each comparison of the protocol plans, as stated before any arm runs:
    ``starts``, its matched starts by how independent each is; ``planned``, per start and
    arm the stage and the length it is set to sample (``length`` in ``unit``, ps or steps;
    None where the stage states neither); ``shorter_over_longer``, per start the shortest
    planned length over the longest, None where the arms' lengths are not in one unit;
    ``competing_explanation``; and ``expected_sign`` and ``meaningful_effect``, each as
    declared, None where the comparison declares none."""
    facts = []
    if isinstance(spec.workflow.design, SingleStateDesign):
        return facts
    for name, c in spec.workflow.design.comparisons.items():
        starts: dict[str, list[str]] = {}
        planned, ratios = [], {}
        for start in c.matched_starts:
            starts.setdefault(start.independence, []).append(start.id)
            rows = []
            for arm in c.arms:
                stage = spec.stage(start.stages[arm])
                length, unit = ((stage.duration_ps, "ps") if stage.duration_ps is not None
                                else (stage.steps, "steps") if stage.steps is not None
                                else (None, None))
                rows.append({"start": start.id, "arm": arm, "stage": stage.name,
                             "length": length, "unit": unit})
            lengths = [row["length"] for row in rows]
            ratios[start.id] = (min(lengths) / max(lengths) if None not in lengths
                                and len({row["unit"] for row in rows}) == 1 and max(lengths)
                                else None)
            planned += rows
        facts.append({"comparison": name, "starts": starts, "planned": planned,
                      "shorter_over_longer": ratios, "expected_sign": c.expected_sign,
                      "meaningful_effect": c.meaningful_effect,
                      "competing_explanation": c.competing_explanation})
        words = design_words(facts[-1])
        facts[-1]["summary"] = f"{name}: " + "; ".join(words)
        facts[-1]["handoff"] = f"{name}: " + "; ".join([
            *reversed(words), *(f"{how.replace('_', ' ')} {', '.join(ids)}"
                                for how, ids in starts.items())])
    return facts


def design_words(facts: dict) -> list[str]:
    """One comparison's planned design (``comparison_facts``) as the approval states it:
    the length each arm is set to sample from each start with the shortest over the
    longest, and the sign and smallest effect declared, each said to be not declared where
    the comparison states none."""
    by_start: dict[str, list[str]] = {}
    for row in facts["planned"]:
        length = f"{row['length']:g} {row['unit']}" if row["unit"] else "no length stated"
        by_start.setdefault(row["start"], []).append(f"{row['arm']} {length}")
    sampling = []
    for start, arms in by_start.items():
        ratio = facts["shorter_over_longer"][start]
        sampling.append(f"{start}: {', '.join(arms)}" + (
            f" (shorter over longer {ratio:.3g})" if ratio is not None else ""))
    return ["planned sampling: " + "; ".join(sampling),
            "declared before the runs: " + "; ".join(
                f"{word} {'not declared' if facts[key] is None else facts[key]}"
                for word, key in (("expected sign", "expected_sign"),
                                  ("smallest effect that matters", "meaningful_effect")))]


def design_lines(spec: SimulationSpec, pad: str) -> tuple[list[str], list[dict]]:
    """The planned comparisons and any primary bindings shown at approval."""
    design = spec.workflow.design
    planned = comparison_facts(spec)
    lines = []
    if planned:
        lines.append(pad + "comparisons:")
    designs = {facts["comparison"]: facts for facts in planned}
    for name, c in getattr(design, "comparisons", {}).items():
        effect = (f", expected sign {c.expected_sign}" if c.expected_sign else "") + (
            f", smallest effect that matters {c.meaningful_effect:g}"
            if c.meaningful_effect is not None else "")
        lines += [
            f"{pad}  {name}: {c.observable} of arms {', '.join(c.arms)}; contrast "
            + " minus ".join(c.contrast_arms()) + effect,
            f"{pad}    hypothesis: {c.hypothesis}",
            f"{pad}    competing explanation: {c.competing_explanation}",
            f"{pad}    matched starts: " + "; ".join(
                f"{s.id} ({s.independence.replace('_', ' ')}"
                + (f", of follow-up {s.followup}" if s.followup else "") + ": "
                + ", ".join(f"{arm} on {stage}" for arm, stage in s.stages.items()) + ")"
                for s in c.matched_starts),
            *(f"{pad}    {line}" for line in design_words(designs[name])),
            f"{pad}    follow-ups allowed: " + ("; ".join(
                f"{f.id} when {f.trigger}"
                for f in c.allowed_followups) or "none")]
    if not isinstance(design, NamedComparisons):
        lines += _binding_lines(design, pad)
    return lines, planned
