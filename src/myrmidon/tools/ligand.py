"""A small molecule parametrised as the engine that builds the system reads it: atom types,
charges, coordinates, a topology and its heavy atoms' position restraints.

The force-field family, the protonation and the net charge are the researcher's; the
engine's adapter runs the parametrisation and checks what it wrote."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.contracts import Contract, Produces, new_atoms
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.registry import adapter_with


class LigandParams(BaseModel):
    structure: str = Field(description="the ligand's coordinates (.pdb or .mol2), one "
                           "molecule; one of structure_select's ligand files for a deposited one")
    net_charge: int = Field(description="the ligand's net charge in its protonation state")
    hydrogens: Literal["present", "add_by_valence", "add_at_ph"] = Field(
        description="'present': the structure carries every hydrogen; 'add_by_valence': "
        "Open Babel completes every valence (each group neutral); 'add_at_ph': Open Babel "
        "protonates for the pH given in ph")
    ph: float | None = Field(default=None, description="the pH, with add_at_ph")
    atom_types: Literal["gaff2", "gaff"] = Field(description="the atom-type family")
    charge_method: Literal["bcc", "gas"] = Field(
        description="'bcc': AM1-BCC, from an AM1 calculation with sqm; 'gas': Gasteiger")
    name: str | None = Field(
        default=None, max_length=5,
        description="the molecule and residue name in the topology (default: the "
        "structure's residue name)")
    dictionary_formula: bool = Field(
        default=True, description="hold the molecule to its residue code's dictionary formula "
        "at the stated charge, when its selection looked it up; false for a molecule that "
        "differs from it on purpose (a covalent adduct, a modified form), said in the report")
    restraint_fc: float = Field(
        default=1000.0, gt=0,
        description="force constant of the heavy atoms' position restraints, kJ/mol/nm²")

    @model_validator(mode="after")
    def _ph_with_ph(self) -> LigandParams:
        if (self.hydrogens == "add_at_ph") != (self.ph is not None):
            raise ValueError("give ph exactly when hydrogens is 'add_at_ph'")
        return self


@tool(
    "ligand_parametrize",
    description="Parametrise a small organic molecule (acpype: GAFF2/GAFF types, AM1-BCC/"
                "Gasteiger charges): coordinates, .itp, topology and heavy-atom restraints. "
                "Types, charge method, protonation and net charge are the researcher's; the "
                "charges must sum to the net charge.",
    tags={"prep", "ligand"},
    requires={"acpype"},
    contract=Contract(consumes={"structure": "structure"},
                      produces=(Produces("structure", layout_of=new_atoms), Produces("itp"),
                                Produces("topology"), Produces("position_restraints"))),
)
def ligand_parametrize(ctx: ToolContext, params: LigandParams) -> Observation:
    engine = adapter_with("parametrize_ligand")
    if engine is None:
        return Observation(ok=False, summary="no engine here parametrises a small molecule")
    return engine.parametrize_ligand(ctx, params)
