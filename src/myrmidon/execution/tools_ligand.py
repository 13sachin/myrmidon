"""A small molecule parametrised as the engine that builds the system reads it: atom types,
charges, coordinates, a topology and its heavy atoms' position restraints.

The force-field family, the protonation and the net charge are the researcher's; the
engine's adapter runs the parametrisation and checks what it wrote."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.contracts import Contract, Produces, new_atoms
from myrmidon.core.evidence import Basis, unresolved
from myrmidon.core.lineage import choice_met
from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import PREVIEW_HELP, ToolContext, precheck, tool
from myrmidon.core.validation import Precondition
from myrmidon.engines.registry import StageJob, adapter_with
from myrmidon.execution.backend import Resources
from myrmidon.execution.jobs import submit_job


class LigandParams(BaseModel):
    #: the fields this call's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("walltime_min",)
    #: a charge calculation that fits the session envelope runs there, not as a job
    SESSION_OK: ClassVar[bool] = True
    #: the parameters a state's candidate fills in; given by hand, they state a state that
    #: is not among those computed
    STATE_FIELDS: ClassVar[tuple[str, ...]] = ("hydrogens", "ph", "smiles", "net_charge")

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    structure: str = Field(description="the ligand's coordinates, one molecule: one of "
                           "structure_select's ligand files (.pdb, heavy atoms) for a deposited "
                           "one, or a bonded .sdf or .mol2 that states its bonds and charges")
    state: str | None = Field(
        default=None,
        description="chemical state: the key of the state taken, exactly as the selection "
        "that wrote the structure states it among the molecule's possible states; the "
        "harness fills in how its hydrogens are placed and its net charge")
    by: Literal["researcher", "protocol"] | None = Field(
        default=None,
        description="'researcher', only to report a state the researcher named (in the "
        "goal or an answer), with state and their words in said. Otherwise leave state, by, "
        "said and protocol out: the harness takes the state the pKa model gives (protocol), "
        "or the call waits and its result is the question to put to the researcher. Words "
        "that only say to go on name no state")
    protocol: Literal["dimorphite_dl"] | None = Field(
        default=None,
        description="with by='protocol', as the harness records the state it took: "
        "'dimorphite_dl', Dimorphite-DL's pKa rules at pH 7.4 on the compound as PubChem "
        "registers it; where it gives no state, several, or has no compound record, the "
        "researcher is asked")
    said: str = Field(default="", description="with by='researcher': the researcher's words "
                      "naming the state, as they wrote them")
    net_charge: int | None = Field(
        default=None, description="chemical state, only for a state that is not among "
        "those computed (no state): its net charge, with hydrogens")
    multiplicity: int = Field(default=1, ge=1, description="chemical state: spin "
                              "multiplicity (2S+1), passed to the charge calculation; 1 is a "
                              "singlet")
    charge_keywords: str | None = Field(default=None, min_length=1,
        description="force field and charges: sqm charge-program keywords as one string, "
        "passed through ACPYPE -k; replaces its default keyword string, so include the "
        "settings the calculation needs")
    hydrogens: Literal["present", "add_by_valence", "add_at_ph", "from_dictionary",
                       "from_record", "from_smiles"] | None = (
        Field(default=None,
              description="chemical state, only for a state that is not among those "
              "computed (no state): where the molecule's state comes from. 'from_record': the "
              "compound as PubChem registers it (the selection's record); 'from_smiles': the "
              "SMILES given in smiles; 'from_dictionary': the dictionary's drawing at its "
              "reference charge; 'add_at_ph': Dimorphite-DL's pKa rules at the pH given in "
              "ph; 'present': a bonded .sdf/.mol2 that carries every hydrogen; "
              "'add_by_valence': a bonded .sdf/.mol2 filled as drawn. A .pdb states no bond "
              "orders or charges: 'present' and 'add_by_valence' need a bonded file"))
    smiles: str | None = Field(default=None, min_length=1, description="chemical state: the "
                               "state as a SMILES of this molecule, with from_smiles; atom-map "
                               "numbers in it are read as the dictionary's heavy-atom "
                               "positions (index + 1), as a computed state's SMILES carries them")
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
        description="what the state taken rests on, as the researcher or the sources "
        "state it: one sentence and its references (events or files of this study, sources "
        "as cited), recorded with the result and shown at approval; it settles no state")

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
        if (self.hydrogens is None) != (self.net_charge is None):
            raise ValueError("give hydrogens and net_charge together")
        if (self.hydrogens == "add_at_ph") != (self.ph is not None):
            raise ValueError("give ph exactly when hydrogens is 'add_at_ph'")
        if (self.hydrogens == "from_smiles") != (self.smiles is not None):
            raise ValueError("give smiles exactly when hydrogens is 'from_smiles'")
        if (self.by == "protocol") != (self.protocol is not None):
            raise ValueError("give protocol exactly when by is 'protocol'")
        if self.by == "researcher" and not self.said.strip():
            raise ValueError("give said, the researcher's words, with by='researcher'")
        if self.by == "researcher" and self.state is None and self.hydrogens is None:
            raise ValueError("by='researcher' reports a state the researcher named: give "
                             "state, or the state's own hydrogens and net_charge")
        named = [f for f in ("state", *self.STATE_FIELDS) if getattr(self, f) is not None]
        # a call the protocol settled is recorded with its state filled in, and is made again
        # so; the harness holds such fields to the protocol's own state
        recorded = None not in (self.state, self.hydrogens, self.net_charge)
        if self.by == "protocol" and named and not recorded:
            raise ValueError(f"a protocol names the state: leave {', '.join(named)} unset "
                             "with by='protocol'")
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
     'state',
     'net_charge',
     'hydrogens',
     'ph',
     'atom_types',
     'charge_method',
     'restraint_fc'),
    description="Parametrise a small organic molecule (acpype: GAFF2/GAFF types, AM1-BCC/"
                "Gasteiger charges): coordinates, .itp, topology and heavy-atom restraints. "
                "Its state is one of those the selection computed, the researcher's to name "
                "where more than one is possible; the charges sum to its net charge.",
    tags={"prep", "ligand"},
    requires={"acpype"},
    expensive=True,
    contract=Contract(consumes={"structure": "structure"},
                      produces=(Produces("structure", layout_of=new_atoms), Produces("itp"),
                                Produces("topology"), Produces("position_restraints")),
                      realises={"ligand_state": "structure"}),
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
    """What stops the call before anything runs: a state that is none of those the study
    states for the structure, named with them, whatever else the call gives; else a basis
    citing what the study does not hold, and what the engine that parametrises states."""
    met = choice_met(ctx.workspace, "ligand_state", params.structure)
    states = met[0].candidates if met else ()
    named = params.state is not None and params.state.strip() not in {c.key for c in states}
    if ctx.workspace.resolve(params.structure).is_file() and (
            named or params.hydrogens is None or params.net_charge is None):
        return [Precondition(
            id="LIGAND_STATE_UNKNOWN",
            message=f"'{params.state}' is none of the states computed for {params.structure}: "
            + ("; ".join(f"'{c.key}' ({c.label})" for c in states) or "none are stated"),
            suggestion="set state to one of these keys, exactly as written" if states else
            "leave state out and give the state's own hydrogens and net_charge, with by and "
            "said", needs=["state"], details={"states": [c.key for c in states]})]
    engine = adapter_with("ligand_findings")
    return [*unresolved(params.basis, ctx.workspace),
            *(engine.ligand_findings(ctx, params) if engine is not None else [])]
