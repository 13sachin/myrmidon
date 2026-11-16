"""A small molecule parametrised as the engine that builds the system reads it: atom types,
charges, coordinates, a topology and its heavy atoms' position restraints.

The force-field family, the protonation and the net charge are the researcher's; the
engine's adapter runs the parametrisation and checks what it wrote."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.contracts import Contract, Produces, new_atoms
from myrmidon.core.evidence import Basis, unresolved
from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import PREVIEW_HELP, ToolContext, precheck, tool
from myrmidon.engines.registry import StageJob, adapter_with
from myrmidon.execution.backend import Resources
from myrmidon.execution.jobs import submit_job


class LigandParams(BaseModel):
    #: the fields this call's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("walltime_min",)
    #: a charge calculation that fits the session envelope runs there, not as a job
    SESSION_OK: ClassVar[bool] = True

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    structure: str = Field(description="the ligand's coordinates (.pdb or .mol2), one "
                           "molecule; one of structure_select's ligand files for a deposited one")
    net_charge: int = Field(description="chemical state: the net charge of the form taken; "
                            "with the hydrogens of one of the candidate forms the selection "
                            "states (LIGAND_STATE_FACTS), that form's charge")
    multiplicity: int = Field(default=1, ge=1, description="chemical state: spin "
                              "multiplicity (2S+1), passed to the charge calculation; 1 is a "
                              "singlet")
    charge_keywords: str | None = Field(default=None, min_length=1,
        description="force field and charges: sqm charge-program keywords as one string, "
        "passed through ACPYPE -k; replaces its default keyword string, so include the "
        "settings the calculation needs")
    hydrogens: Literal["present", "add_by_valence", "add_at_ph", "from_dictionary"] = Field(
        description="chemical state: how hydrogens are placed; each mode but 'present' "
        "gives one of the candidate forms LIGAND_STATE_FACTS states. 'from_dictionary': the "
        "dictionary's own hydrogens, its reference form at its reference charge; "
        "'add_by_valence': Open Babel completes every valence (each group neutral); "
        "'add_at_ph': Open Babel's pH model at the pH given in ph (one rule set; the "
        "selection states it at a reference pH); both take the dictionary's bond orders when "
        "its atoms are the deposit's. 'present': the structure carries every hydrogen")
    ph: float | None = Field(default=None, description="chemical state: the pH, with "
                             "add_at_ph")
    atom_types: Literal["gaff2", "gaff"] = Field(description="force field: the atom-type "
                                                 "family")
    charge_method: Literal["bcc", "gas"] = Field(
        description="force field and charges: 'bcc': AM1-BCC, from an AM1 calculation with "
        "sqm; 'gas': Gasteiger")
    name: str | None = Field(
        default=None, max_length=5,
        description="the molecule and residue name in the topology (default: the "
        "structure's residue name)")
    restraint_fc: float = Field(
        default=1000.0, gt=0,
        description="force field: force constant of the heavy atoms' position restraints, "
        "kJ/mol/nm²")
    basis: Basis | None = Field(
        default=None,
        description="chemical state: why this form (hydrogens and net charge): one sentence "
        "and what it rests on (events or files of this study, sources as cited, the "
        "researcher's words); recorded with the result and shown at approval")

    walltime_min: int | None = Field(
        default=None, ge=1,
        description="minutes the charge calculation may run: within the session's envelope "
        "it runs here, above it it is a job; unset: estimated from the atom count and the "
        "pace measured on this machine")

    def resources(self) -> Resources:
        """What the charge calculation books: one core, a serial program, for its minutes."""
        return Resources(ntasks=1, cpus_per_task=1, walltime_min=self.walltime_min or 1)

    def sized(self, ctx: ToolContext) -> LigandParams:
        """The walltime a call states none of, estimated by the engine that charges it."""
        engine = adapter_with("charge_walltime")
        if self.walltime_min is not None or engine is None:
            return self
        minutes, _ = engine.charge_walltime(ctx, self)
        return self.model_copy(update={"walltime_min": minutes})

    @model_validator(mode="after")
    def _ph_with_ph(self) -> LigandParams:
        if (self.hydrogens == "add_at_ph") != (self.ph is not None):
            raise ValueError("give ph exactly when hydrogens is 'add_at_ph'")
        if self.charge_keywords is not None:
            # ACPYPE puts these inside double quotes in its Antechamber shell command.
            if any(c in self.charge_keywords for c in ('"', '$', '`', '\\')) or any(
                    ord(c) < 32 or ord(c) == 127 for c in self.charge_keywords):
                raise ValueError("charge_keywords cannot contain double quotes, shell "
                                 "substitutions, backslashes or control characters")
            if self.charge_method != "bcc":
                raise ValueError("charge_keywords apply to the sqm calculation (charge_method=bcc)")
        return self


@tool(
    "ligand_parametrize",
    report_params=('structure',
     'net_charge',
     'hydrogens',
     'ph',
     'atom_types',
     'charge_method',
     'restraint_fc'),
    description="Parametrise a small organic molecule (acpype: GAFF2/GAFF types, AM1-BCC/"
                "Gasteiger charges): coordinates, .itp, topology and heavy-atom restraints. "
                "Types, charge method, protonation and net charge are the researcher's; the "
                "charges must sum to the net charge.",
    tags={"prep", "ligand"},
    requires={"acpype"},
    expensive=True,
    contract=Contract(consumes={"structure": "structure"},
                      produces=(Produces("structure", layout_of=new_atoms), Produces("itp"),
                                Produces("topology"), Produces("position_restraints"))),
)
def ligand_parametrize(ctx: ToolContext, params: LigandParams) -> Observation:
    precheck(ctx, [*unresolved(params.basis, ctx.workspace), *_checks(ctx, params)])
    engine = adapter_with("parametrize_ligand")
    if engine is None:
        return failed("LIGAND_ENGINE_UNAVAILABLE", "no engine here parametrises a small "
                      "molecule")
    made = engine.parametrize_ligand(ctx, params)
    if not isinstance(made, StageJob):
        return made
    job_id, est = submit_job(ctx, made.spec, kind=made.kind, label=made.label, meta=made.meta)
    return Observation(ok=True, summary=f"submitted as {job_id}, est. {est} core-h: "
                       f"{made.summary}", job_id=job_id, core_h_estimate=est, placement="job",
                       molecule=made.meta.get("molecule"), command=made.spec.argv)


def _checks(ctx: ToolContext, params: LigandParams) -> list:
    """What stops the call before anything runs, as the engine that parametrises states it."""
    engine = adapter_with("ligand_findings")
    return engine.ligand_findings(ctx, params) if engine is not None else []
