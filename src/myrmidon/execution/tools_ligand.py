"""A small molecule parametrised as the engine that builds the system reads it: atom types,
charges, coordinates, a topology and its heavy atoms' position restraints.

The state (protonation, tautomer, net charge) is given, as a bonded file or a SMILES laid on
the deposited atoms, and the force-field family chosen; the engine's adapter runs the
parametrisation and checks what it wrote."""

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
    structure: str = Field(description="the ligand's coordinates, one molecule: one of "
                           "structure_select's ligand files (.pdb, heavy atoms) for a deposited "
                           "one, or a bonded .sdf or .mol2 that states its bonds, charges and "
                           "hydrogens")
    smiles: str | None = Field(
        default=None, min_length=1,
        description="chemical state, required with a .pdb: the protonation, tautomer and "
        "bond orders as a SMILES of this molecule, laid on the deposited heavy atoms; "
        "atom-map numbers in it are read as the dictionary's heavy-atom positions (index + 1)")
    ph: float | None = Field(default=None, description="chemical state, with smiles: the "
                             "pH at which Dimorphite-DL protonates the SMILES, only when that "
                             "is asked for")
    net_charge: int = Field(description="chemical state: the net charge of the state "
                            "parametrised")
    multiplicity: int = Field(default=1, ge=1, description="chemical state: spin "
                              "multiplicity (2S+1), passed to the charge calculation; 1 is a "
                              "singlet")
    atom_types: Literal["gaff2", "gaff"] = Field(description="force field: the atom-type "
                                                 "family")
    charge_method: Literal["bcc", "gas"] = Field(
        description="force field and charges: 'bcc': AM1-BCC, from an AM1 calculation with "
        "sqm; 'gas': Gasteiger")
    charge_keywords: str | None = Field(default=None, min_length=1,
        description="force field and charges: sqm charge-program keywords as one string, "
        "passed through ACPYPE -k; replaces its default keyword string, so include the "
        "settings the calculation needs")
    name: str | None = Field(
        default=None, max_length=5,
        description="the molecule and residue name in the topology (default: the "
        "structure's residue name)")
    restraint_fc: float = Field(
        default=1000.0, gt=0,
        description="force field: force constant of the heavy atoms' position restraints, "
        "kJ/mol/nm²")
    by: Literal["researcher", "model"] = Field(
        default="model", description="who chose the state: 'researcher' only for one they "
        "named, with their words in said")
    said: str = Field(default="", description="with by='researcher': their words, verbatim")
    basis: Basis | None = Field(
        default=None,
        description="what the state rests on: one sentence and its references (events or "
        "files of this study, sources as cited), recorded with the result and shown at "
        "approval")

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
    def _state_given(self) -> LigandParams:
        if self.ph is not None and self.smiles is None:
            raise ValueError("ph protonates the SMILES given: give smiles with it")
        if self.by == "researcher" and not self.said.strip():
            raise ValueError("give said, the researcher's words, with by='researcher'")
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
    report_params=('structure', 'smiles', 'ph', 'net_charge', 'atom_types', 'charge_method',
                   'restraint_fc'),
    description="Parametrise a small organic molecule (acpype: GAFF2/GAFF types, AM1-BCC/"
                "Gasteiger charges) in the state given: coordinates, .itp, topology and "
                "heavy-atom restraints, the topology held to the molecule and its net charge.",
    tags={"prep", "ligand"},
    requires={"acpype"},
    expensive=True,
    contract=Contract(consumes={"structure": "structure"},
                      produces=(Produces("structure", layout_of=new_atoms), Produces("itp"),
                                Produces("topology"), Produces("position_restraints"))),
)
def ligand_parametrize(ctx: ToolContext, params: LigandParams) -> Observation:
    precheck(ctx, _checks(ctx, params))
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
    """What stops the call before anything runs: a basis citing what the study does not
    hold, and what the engine that parametrises states."""
    engine = adapter_with("ligand_findings")
    return [*unresolved(params.basis, ctx.workspace),
            *(engine.ligand_findings(ctx, params) if engine is not None else [])]
