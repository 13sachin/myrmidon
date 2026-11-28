"""The structure tools: fetch a deposited structure, select what it contributes to a system,
parametrise a ligand, and build the simulation system.

Structure tools: fetch a deposited structure, and select what it contributes to a system.

A deposited structure carries more than the system a study simulates: crystal waters,
buffer and cryo-protectant molecules, alternate locations, other copies of the chain.
GROMACS reads what it is given: pdb2gmx keeps the first alternate location of every atom
without saying so, and solvate refuses a box that already holds waters. The selection is
made here, once, on the deposit read whole (an mmCIF entry of any size, with chain ids of
any length), every count it drops reported, and the residues it changes listed.

A small molecule parametrised as the engine that builds the system reads it: atom types,
charges, coordinates, a topology and its heavy atoms' position restraints.

The state (protonation, tautomer, net charge) is given, as a bonded file or a SMILES laid on
the deposited atoms, and the force-field family chosen; the engine's adapter runs the
parametrisation and checks what it wrote.

A simulation system built in one call from a structure and its components: topology,
box, water, ions and index.

The force field, the water model, the box and the ions are the researcher's; the engine's
adapter runs each step on files of its own and returns every completed step's files when a
later one fails, so system_build can continue from those files.
"""

from __future__ import annotations

from typing import ClassVar, Literal

import httpx
from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract, Produces, new_atoms
from myrmidon.core.evidence import Basis, SelectedLigand, StructurePreparation, unresolved
from myrmidon.core.lineage import written_with
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import PREVIEW_HELP, ToolContext, precheck, tool
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws, stage_output
from myrmidon.engines.registry import StageJob, adapter_with
from myrmidon.engines.structure.prepare import (
    apply_mutations,
    beyond_pdb_format,
    build_missing_atoms,
    chain_gap_findings,
    discarded_chain_findings,
    hetero_chain_ids,
    inspect_pdb_atoms,
    ligand_bond_findings,
    ligand_instances,
    one_letter_chains,
    partition,
    pdb_records,
    read_structure_atoms,
    resolve_altlocs,
    save_residue_map,
    selection_finding,
    write_component,
    write_instances,
)
from myrmidon.execution.backend import Resources
from myrmidon.execution.gate import submission_gate
from myrmidon.execution.jobs import submit_job
from myrmidon.knowledge.chemistry import water_names
from myrmidon.knowledge.databases import ccd_facts

_NO_GEMMI = "reading mmCIF needs gemmi (pip install 'myrmidon[structure]')"


class FetchPdbParams(BaseModel):
    pdb_id: str | None = Field(default=None, description="4-character RCSB PDB id, e.g. 1ABC")
    component: str | None = Field(default=None, pattern=r"^[A-Za-z0-9]{1,5}$",
        description="chemical component code; writes the dictionary's ideal reference "
        "coordinates with bonds and a ligand sidecar. Give component or pdb_id")

    @model_validator(mode="after")
    def _one_source(self) -> FetchPdbParams:
        if (self.pdb_id is None) == (self.component is None):
            raise ValueError("give exactly one of pdb_id or component")
        return self


@tool(
    "fetch_pdb",
    report_params=('pdb_id',),
    description="Fetch a PDB entry as mmCIF with its chains and experimental conditions, "
    "or a component's ideal coordinates with bonds and ligand sidecar. The dictionary's "
    "reference form is not its protonation at the study's pH.",
    tags={"knowledge", "structures"},
    contract=Contract(produces=(Produces("structure", layout_of=new_atoms),)),
)
def fetch_pdb(ctx: ToolContext, params: FetchPdbParams) -> Observation:
    if params.component is not None:
        code = params.component.upper()
        entry = ccd_facts(code)
        if not entry:
            return failed("CCD_COMPONENT_UNAVAILABLE", f"could not read component {code}",
                          "check the component code and dictionary availability")
        stage = ctx.workspace.stage("fetch")
        try:
            lig = write_component(stage, code, entry)
        except ValueError as exc:
            return refused([selection_finding("STRUCTURE_EXCEEDS_PDB_FORMAT", str(exc),
                                               "supply a supported structure file", ["component"])])
        if lig is None:
            return refused([selection_finding(
                "COMPONENT_COORDINATES_ABSENT",
                f"no complete ideal coordinate table was available for component {code}",
                "supply the component's structure file", ["component"])])
        artifact = ArtifactRef.from_path(stage / lig["file"], "structure", root=ctx.workspace.root)
        findings = _ligand_findings([lig])
        return Observation(
            ok=True, summary=f"Fetched component {code}: {lig['atoms']} atoms at dictionary "
            "ideal coordinates, with bonds and ligand sidecar; the reference form is not "
            "a protonation assignment at the study's pH",
            source=f"ccd:{code}:ideal", artifacts=[artifact],
            ligands=[lig],
            n_atoms=lig["atoms"], findings=findings,
            result=StructurePreparation(phase="fetched", chains=["A"], n_atoms=lig["atoms"],
                ligands=[SelectedLigand(label=lig["label"], path=artifact.path,
                                        sha256=artifact.sha256)]))
    pdb_id = params.pdb_id.strip().lower()
    if len(pdb_id) != 4 or not pdb_id.isalnum():
        return failed("PDB_ID_INVALID", f"'{params.pdb_id}' is not a valid 4-character PDB id",
                      "set pdb_id to the entry's 4-character id, found with lookup source=pdb",
                      source=f"rcsb:{params.pdb_id}")
    try:
        resp = httpx.get(f"https://files.rcsb.org/download/{pdb_id}.cif", timeout=60,
                         follow_redirects=True)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return failed("PDB_ENTRY_NOT_FOUND", f"RCSB holds no entry {pdb_id.upper()}",
                          "set pdb_id to an entry found with lookup source=pdb",
                          source=f"rcsb:{pdb_id}")
        return failed("RCSB_REQUEST_FAILED", f"RCSB fetch failed for {pdb_id}: {exc}",
                      source=f"rcsb:{pdb_id}")
    except httpx.HTTPError as exc:
        return failed("RCSB_REQUEST_FAILED", f"RCSB fetch failed for {pdb_id}: {exc}",
                      source=f"rcsb:{pdb_id}")
    path = ctx.workspace.stage("fetch") / f"{pdb_id}.cif"
    path.write_bytes(resp.content)
    fetched = [ArtifactRef.from_path(path, "structure", root=ctx.workspace.root)]
    try:
        reading = read_structure_atoms(path)
        atoms, deposit = reading.value
    except ImportError:
        return refused([selection_finding("STRUCTURE_READER_MISSING", _NO_GEMMI,
                                          "install it", [])],
                       summary=f"Fetched {pdb_id.upper()}, which {_NO_GEMMI}",
                       source=f"rcsb:{pdb_id}", artifacts=fetched)
    profile, _ = inspect_pdb_atoms(atoms, deposit=deposit)
    chains = sorted({a.chain for a in atoms})
    hets = sorted({a.resname for a in atoms if a.record == "HETATM"} - water_names())
    return Observation(
        ok=True,
        summary=f"Fetched {pdb_id.upper()}: {len(atoms)} atoms, chains {chains}, non-water "
        f"heteroatoms {hets or 'none'}"
        + (f", {deposit.resolution_a:g} A" if deposit.resolution_a else "")
        + (f", crystallised at pH {deposit.experimental_ph:g}"
           if deposit.experimental_ph is not None else ""),
        source=f"rcsb:{pdb_id}", artifacts=fetched, n_atoms=len(atoms), chains=chains,
        result=StructurePreparation(phase="fetched", chains=chains, n_atoms=len(atoms)),
        findings=reading.findings(str(path)),
        het_residues=hets, system_profile=profile.model_dump(exclude_defaults=True))


def _listed(atoms: dict[str, list[str]]) -> str:
    return "; ".join(f"{r} {' '.join(n)}" for r, n in atoms.items())


class StructureSelectParams(BaseModel):
    structure: str = Field(description="deposited structure (.cif or .pdb), workspace-relative")
    chains: list[str] = Field(
        min_length=1, description="chain ids whose polymer (ATOM records) is kept as the "
        "macromolecule, as the deposit names them, e.g. ['A']")
    ligand: str | None = Field(
        default=None, description="residue name of one ligand copy to split out (e.g. "
        "'LIG'); null with no ligands is an apo system")
    ligand_chain: str | None = Field(
        default=None, description="that copy's chain, when the residue name occurs in more "
        "than one chain")
    ligand_resid: int | None = Field(
        default=None, description="that copy's residue number, when the residue name occurs "
        "more than once")
    ligands: list[str] = Field(
        default_factory=list, description="residue names split out at every copy in the kept "
        "chains (a cofactor and a substrate; one cofactor per chain of a dimer), each copy "
        "its own file")
    keep: list[str] = Field(
        default_factory=list,
        description="residue names of heteroatoms kept with the macromolecule (a "
        "structural metal such as 'ZN', crystal waters as 'HOH'), each written after TER "
        "as a chain of its own so pdb2gmx types it apart from the polymer; every other "
        "HETATM residue is discarded and counted")
    mutations: list[str] = Field(
        default_factory=list,
        description="residue identity changes, as CHAIN:OLD<number>->NEW: a protonation "
        "state is a rename ('A:HIS64->HIE', 'A:ASP25->ASH'), which pdb2gmx then keeps; any "
        "other residue a side chain built by PDBFixer ('A:LEU99->ALA'). The states are the "
        "researcher's")
    build_missing_atoms: bool = Field(
        default=True,
        description="build the heavy atoms residues of the kept chains lack (a side chain "
        "the deposit leaves out as disordered; pdb2gmx refuses a residue without them) from "
        "the residue's template with PDBFixer, each one listed; false keeps the residues "
        "as deposited. Missing residues are never built")
    altloc: str = Field(
        default="A", min_length=1, max_length=1,
        description="the alternate location kept where atoms have more than one")
    split_at_gaps: bool = Field(
        default=False, description="write a chain end at each gap supported by deposited "
        "missing-residue records; no missing residues or terminal caps are added")
    protein_output: str = Field(default="protein.pdb", description="bare file name")

    @model_validator(mode="after")
    def _named_once(self) -> StructureSelectParams:
        if self.ligand is not None and self.ligand in self.ligands:
            raise ValueError(f"{self.ligand} is named in ligand and in ligands; name it once")
        return self


def _relabel(label: str, chains: dict[str, str]) -> str:
    """``"X:REST"`` with its chain X as ``chains`` maps it."""
    chain, sep, rest = label.partition(":")
    return f"{chains.get(chain, chain)}{sep}{rest}"


@tool(
    "structure_select",
    report_params=('structure', 'chains', 'ligand', 'ligands', 'keep', 'mutations', 'altloc'),
    description="Split a deposited structure (.cif or .pdb) into the macromolecule (chains kept, "
                "residues mutated or protonated as named), one file per ligand copy, and what "
                "is discarded (waters, buffer, other chains, alternate locations), with counts "
                "and dictionary facts.",
    tags={"prep", "structures"},
    contract=Contract(consumes={"structure": "structure"},
                      produces=(Produces("structure"),)),
)
def structure_select(ctx: ToolContext, params: StructureSelectParams) -> Observation:
    source = resolve_in_ws(ctx, params.structure)

    read_findings: list[Finding] = []

    def refuse(summary: str, finding: Finding) -> Observation:
        return refused([finding, *read_findings], summary=summary)

    try:
        reading = read_structure_atoms(source)
        raw, deposit = reading.value
        read_findings = reading.findings(str(source))
    except ImportError:
        return refuse(f"{params.structure} is mmCIF", selection_finding(
            "STRUCTURE_READER_MISSING", _NO_GEMMI, "install it, or give the entry as .pdb", []))
    if any(u.section in ("ATOM", "HETATM") for u in reading.unread):
        return refused(read_findings, summary="structure atom records could not all be read")
    atoms, n_alt, lacking = resolve_altlocs(raw, params.altloc)
    if lacking:
        return refuse(
            f"{len(lacking)} residue(s) have alternate locations without {params.altloc!r}",
            selection_finding("STRUCTURE_ALTLOC_MISSING",
                              f"residues {', '.join(lacking[:10])} have alternate locations, "
                              f"none of them {params.altloc!r}",
                              "name the location they have in altloc", ["altloc"]))
    present = sorted({a.chain for a in atoms if a.record == "ATOM"})
    missing = [c for c in params.chains if c not in present]
    if missing:
        return refuse(
            f"no polymer chain {', '.join(missing)} in {params.structure}",
            selection_finding("STRUCTURE_CHAIN_NOT_FOUND",
                              f"chains {missing} carry no ATOM records; the file's chains are "
                              f"{present}", "name chains the file has", ["chains"]))
    instances, refusal = ligand_instances(
        atoms, params.chains, params.ligands,
        (params.ligand, params.ligand_chain, params.ligand_resid) if params.ligand else None)
    if refusal is not None:
        return refuse(*refusal)
    ligand_atoms = [a for inst in instances for a in inst]
    polymer, hetero, kept, discarded, other_chains = partition(
        atoms, params.chains, params.keep, {id(a) for a in ligand_atoms})
    kept_residues = {a.residue for a in polymer + hetero + ligand_atoms}
    gaps = chain_gap_findings(polymer, deposit)
    advisory = [*discarded_chain_findings(atoms, polymer + hetero + ligand_atoms),
                *ligand_bond_findings(polymer, ligand_atoms, deposit), *gaps]

    # the selected subset as the PDB format holds it: one-character chains, its own serials
    chain_ids = one_letter_chains([a.chain for a in polymer + hetero + ligand_atoms])
    beyond = beyond_pdb_format(polymer + hetero)
    if chain_ids is None or beyond:
        return refuse("the selection does not fit a PDB file", selection_finding(
            "STRUCTURE_EXCEEDS_PDB_FORMAT",
            "the selected atoms hold " + "; ".join(
                beyond or ["more chains than a PDB file has one-character ids"]),
            "select fewer chains; pdb2gmx reads no larger file", ["chains"]))
    deposited = {v: k for k, v in chain_ids.items()}
    gap_labels = {f.details["before"] for f in gaps} if params.split_at_gaps else set()
    end_after = {(chain_ids[a.chain], a.resseq, a.icode) for a in polymer
                 if f"{a.chain}:{a.resname}{a.resseq}{a.icode}" in gap_labels}
    polymer = [a.model_copy(update={"chain": chain_ids[a.chain]}) for a in polymer]
    try:
        polymer, mutated, refusal = apply_mutations(
            polymer, [_relabel(m, chain_ids) for m in params.mutations], end_after=end_after)
    except ImportError:
        return refuse("PDBFixer is not installed", selection_finding(
            "STRUCTURE_PDBFIXER_MISSING", "building a mutated side chain needs PDBFixer "
            "(pip install 'myrmidon[structure]')", "install it", ["mutations"]))
    if refusal is not None:
        return refuse(*refusal)
    mutated = [_relabel(m, deposited) for m in mutated]
    if any("PDBFixer" in m for m in mutated):
        advisory.append(Finding(
            id="STRUCTURE_RESIDUES_MUTATED",
            message="side chains built for " + ", ".join(m for m in mutated if "PDBFixer" in m)
            + ": their positions are modelled, not observed"))

    built: dict[str, list[str]] = {}
    unbuilt = "build_missing_atoms is false"
    if params.build_missing_atoms:
        try:
            polymer, built = build_missing_atoms(polymer, end_after=end_after)
            built = {_relabel(k, deposited): v for k, v in built.items()}
            unbuilt = "PDBFixer did not build them (no template, or not in the kept polymer)"
        except ImportError:
            unbuilt = "PDBFixer is not installed (pip install 'myrmidon[structure]')"
        except Exception as exc:  # noqa: BLE001 - the residues stay as deposited, said
            unbuilt = f"PDBFixer could not build them: {exc}"
    lacking_atoms = {r: n for r, n in deposit.missing.items()
                     if r.split(":", 1)[0] in params.chains and r not in built}
    if built:
        advisory.append(Finding(
            id="STRUCTURE_ATOMS_BUILT",
            message=f"built the heavy atoms {len(built)} residue(s) lacked "
            f"({_listed(built)}) from their templates with PDBFixer: their positions are "
            "modelled, not observed",
            suggestion="build_missing_atoms false keeps the residues as deposited"))
    if lacking_atoms:
        advisory.append(Finding(
            id="STRUCTURE_ATOMS_MISSING",
            message=f"{len(lacking_atoms)} residue(s) lack heavy atoms in the deposit "
            f"({_listed(lacking_atoms)}) and were not built: {unbuilt}",
            means="pdb2gmx refuses a residue without its heavy atoms"))
    # what is kept beside the macromolecule is written as chains of its own, after TER:
    # pdb2gmx types a chain by its residues and refuses one that mixes them
    kept_chains = hetero_chain_ids(list(kept), {a.chain for a in atoms if len(a.chain) == 1}
                                   | set(chain_ids.values()))
    stage = ctx.workspace.stage("select")
    protein_path = stage_output(stage, params.protein_output)
    protein_path.write_text(pdb_records(
        polymer, hetero, kept_chains,
        f"REMARK   myrmidon structure_select from {source.name}: chains "
        f"{' '.join(params.chains)}, altloc {params.altloc}"
        + "".join(f"\nREMARK   chain {k} written as {v}" for k, v in chain_ids.items()
                  if k != v)
        + (f"\nREMARK   built by PDBFixer: {_listed(built)}" if built else "")
        + "".join(f"\nREMARK   mutated: {m}" for m in mutated), end_after=end_after))
    artifacts = [ArtifactRef.from_path(protein_path, "structure", root=ctx.workspace.root)]
    # one file per copy, each with its dictionary facts beside it: advisory, so an offline
    # selection still succeeds, and checked against the copy's own heavy atoms
    facts = {name: ccd_facts(name) for name in dict.fromkeys(i[0].resname for i in instances)}
    ligands = write_instances(stage, instances, deposit.conect, facts, source.name, chain_ids,
                              deposit_atoms=atoms, kept=kept_residues)
    artifacts += [ArtifactRef.from_path(stage / lig["file"], "structure",
                                        root=ctx.workspace.root) for lig in ligands]
    advisory += _ligand_findings(ligands)
    if deposit.models > 1:
        advisory.append(Finding(
            id="STRUCTURE_FIRST_MODEL",
            message=f"{params.structure} holds {deposit.models} models; the first is selected"))
    if n_alt:
        advisory.append(Finding(
            id="STRUCTURE_ALTLOC_CHOSEN",
            message=f"{n_alt} atoms have alternate locations; location {params.altloc!r} "
            "is kept for each", suggestion="name another in altloc to keep it instead"))
    one = ligands[0] if len(ligands) == 1 else None
    profile, res_map = inspect_pdb_atoms(
        atoms, selected_chains=params.chains,
        ligand_name=one["resname"] if one else None, ligand_atoms=ligand_atoms,
        ligand_hydrogens=one["hydrogens"] if one else None,
        ligands=[f"{lig['label']} ({lig['atoms']} atoms, {lig['hydrogens']} hydrogens)"
                 for lig in ligands], deposit=deposit, mutated=mutated)
    save_residue_map(ctx.workspace.root, res_map)
    n_residues = len({a.residue for a in polymer})
    dropped = ", ".join(f"{n} {name}" for name, n in sorted(discarded.items())) or "nothing"
    return Observation(
        ok=True,
        summary=f"Selected chains {', '.join(params.chains)} ({n_residues} residues, "
        f"{len(polymer) + len(hetero)} atoms)"
        + ("; ligands " + ", ".join(f"{lig['label']} ({lig['atoms']} atoms, "
                                    f"{lig['hydrogens']} hydrogens)" for lig in ligands)
           if ligands else "; no ligand")
        + "".join(f"; kept {kept[name]} {name} as chain {cid} after TER"
                  for name, cid in kept_chains.items())
        + f"; discarded {dropped}"
        + (f" and chains {', '.join(sorted(other_chains))}" if other_chains else "")
        + (f"; altloc {params.altloc} kept for {n_alt} atoms" if n_alt else "")
        + "".join(f"; {m}" for m in mutated)
        + (f"; built {sum(map(len, built.values()))} missing heavy atoms in "
           f"{', '.join(built)}" if built else ""),
        artifacts=artifacts,
        result=StructurePreparation(
            phase="selected", chains=params.chains, kept=dict(kept),
            n_atoms=len(polymer) + len(hetero) + sum(lig["atoms"] for lig in ligands),
            ligands=[SelectedLigand(label=lig["label"], path=artifact.path,
                                    sha256=artifact.sha256)
                     for lig, artifact in zip(ligands, artifacts[1:], strict=True)]),
        findings=[*read_findings, *advisory],
        chains=params.chains,
        chain_ids={k: v for k, v in chain_ids.items() if k != v},
        protein_atoms=len(polymer) + len(hetero),
        protein_residues=n_residues,
        kept_hetero=dict(kept),
        kept_chains=kept_chains,
        ligands=ligands,
        ligand=one["resname"] if one else None,
        ligand_chain=one["chain"] if one else None,
        ligand_resid=one["resid"] if one else None,
        ligand_atoms=one["atoms"] if one else None,
        ligand_hydrogens=one["hydrogens"] if one else None,
        mutated=mutated,
        discarded=dict(discarded),
        discarded_chains=sorted(other_chains),
        altloc=params.altloc if n_alt else None,
        altloc_atoms=n_alt,
        built_atoms=built,
        missing_atoms=lacking_atoms,
        models=deposit.models,
        residue_map=res_map,
        system_profile=profile.model_dump(exclude_defaults=True),
    )


def _ligand_findings(ligands: list[dict]) -> list[Finding]:
    """What a ligand copy as deposited says before it is parametrised: fewer heavy atoms than
    the dictionary's molecule, and no hydrogens."""
    out = []
    partial = [f"{lig['label']} ({lig['heavy_atoms']} of {lig['ccd_heavy_atoms']})"
               for lig in ligands if lig["ccd_heavy_atoms"] > lig["heavy_atoms"]]
    if partial:
        out.append(Finding(
            id="STRUCTURE_LIGAND_ATOMS_MISSING",
            message=f"{', '.join(partial)} heavy atoms of the dictionary's are in the deposit: "
            "a partially resolved ligand",
            means="parametrised as it is, it is another molecule than the one named"))
    for lig in ligands:
        out.append(_state_finding(lig))
    bare = [lig["label"] for lig in ligands if lig["hydrogens"] == 0]
    if bare:
        out.append(Finding(
            id="LIGAND_HAS_NO_HYDROGENS",
            message=f"{', '.join(bare)} as deposited carr{'ies' if len(bare) == 1 else 'y'} "
            "no hydrogens: the protonation state is not in the file"))
    return out


def _state_finding(lig: dict) -> Finding:
    """What a selection read of a ligand copy: facts only. Its protonation, tautomer and
    charge state is given to the call that parametrises it."""
    pocket = lig["state"].get("pocket_contacts")
    return Finding(
        id="LIGAND_STATE_FACTS", message=" ".join(lig["facts"]),
        details={"label": lig["label"], "pocket_contacts": (pocket or {}).get("contacts")})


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
    gate=submission_gate,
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


class ComponentIn(BaseModel):
    structure: str = Field(description="its coordinates (.gro) in the system's frame: "
                           "ligand_parametrize's structure")
    itp: str = Field(validation_alias=AliasChoices("itp", "parameters"),
                     description="its molecule (.itp), also spelled parameters: "
                     "ligand_parametrize's, or one built outside (a metal centre, a cofactor)")
    restraints: str | None = Field(
        default=None, description="its heavy atoms' [ position_restraints ], numbered within "
        "it; null takes those the call that wrote its .itp recorded beside it "
        "(ligand_parametrize's), and leaves it unrestrained when none did")
    restraints_define: str | None = Field(
        default=None, description="the define that switches them on (default "
        "POSRES_<MOLECULE>, as ligand_parametrize reports it)")


#: what a component's files are read as
COMPONENT_KINDS = {"structure": "structure", "itp": "itp", "restraints": "position_restraints"}


class BuildParams(BaseModel):
    rebox_from: str | None = Field(default=None, description="replace solvent around this "
                                   "run structure, keeping its solute geometry and ion counts")
    structure: str | None = Field(
        default=None, description="the polymer's structure (.pdb: structure_select's), or "
        "with topology an already parametrised system (.gro); null builds the components "
        "alone in the force field")
    topology: str | None = Field(
        default=None, description="the structure's topology when it is already parametrised "
        "(a membrane system built outside); null runs pdb2gmx on the structure")
    ligands: list[ComponentIn] = Field(default_factory=list,
                                       description="the components placed beside it, in order")
    forcefield: str | None = Field(default=None, description="force field, e.g. "
                                   "'amber99sb-ildn'; required without topology")
    water: str | None = Field(default=None, description="water model, e.g. 'tip3p'; required "
                              "to solvate, null in vacuum")
    ignore_hydrogens: bool = Field(default=False, description="pdb2gmx -ignh")
    termini: dict[str, dict[Literal['start', 'end'], str]] = Field(
        default_factory=dict, description="per input chain, start and end terminus names "
        "from the force field's terminus database, e.g. {'A': {'start': 'NH3+', 'end': 'COO-'}}; "
        "when set, give every terminus the engine asks for; unavailable choices stop preparation")
    disulfides: Literal['as_found', 'none'] | list[tuple[str, str]] = Field(
        default='as_found', description="as_found keeps the engine's automatic selection; "
        "none rejects disulfide links; otherwise pairs of deposited residue labels, "
        "e.g. [['A:CYS6', 'B:CYS12']]. Pairs the engine does not offer are reported")
    merge_chains: Literal['no', 'all'] | list[tuple[str, str]] = Field(
        default='no', description="merge chemical chains into molecule types while retaining "
        "termini: no, all, or pairs of adjacent input chain ids to merge")
    box_type: str | None = Field(default=None, description="cubic | triclinic | dodecahedron "
                                 "| octahedron; null keeps the structure's box")
    distance_nm: float | None = Field(default=None, description="solute-box distance, nm")
    solvate: bool = Field(default=True, description="fill the box with the water model")
    neutralize: bool = Field(default=True, description="add counter-ions to a net charge")
    concentration_mol_l: float | None = Field(default=None, description="salt, mol/l")
    positive_ion: str | None = Field(default=None, description="cation molecule name "
                                     "(default: sodium as the force field's ions.itp names it)")
    negative_ion: str | None = Field(default=None, description="anion molecule name "
                                     "(default: chloride as the force field's ions.itp names it)")
    output_prefix: str = Field(default="system", description="bare name of the .gro/.top")

    @field_validator("water")
    @classmethod
    def _no_water(cls, water: str | None) -> str | None:
        return None if water is None or water.lower() == "none" else water

    @model_validator(mode="after")
    def _complete(self) -> BuildParams:
        if (self.termini or self.disulfides != 'as_found' or self.merge_chains != 'no') and (
                self.topology is not None or self.rebox_from or self.structure is None):
            raise ValueError("termini, disulfides and merge_chains apply when parametrising "
                             "a structure; leave them unset with an existing topology")
        if self.rebox_from:
            if self.structure and self.structure != self.rebox_from:
                raise ValueError("rebox_from is the structure; give only one source")
            self.structure = self.rebox_from
            if self.ligands or self.forcefield or not self.box_type or not self.solvate:
                raise ValueError("reboxing needs a new box and solvent on the existing topology")
            if self.concentration_mol_l or self.positive_ion or self.negative_ion:
                raise ValueError("reboxing preserves the source ion populations")
        if self.structure is None and not self.ligands:
            raise ValueError("give a structure, ligands, or both")
        if self.topology is None and self.forcefield is None and not self.rebox_from:
            raise ValueError("give forcefield: without a topology the system is parametrised "
                             "in it")
        if self.topology is not None:
            if self.structure is None:
                raise ValueError("a topology describes a structure: give that structure")
            if self.forcefield is not None:
                raise ValueError("the topology names its force field; leave forcefield unset")
        if (self.box_type is None) != (self.distance_nm is None):
            raise ValueError("give box_type and distance_nm together")
        if self.solvate and self.box_type is None and self.topology is None:
            raise ValueError("a box to solvate: give box_type and distance_nm")
        if self.solvate and self.water is None:
            raise ValueError("name the water model to solvate with")
        return self

    def sized(self, ctx: ToolContext) -> BuildParams:
        """Each component without restraints given those the call that wrote its molecule's
        bytes recorded with them, so the ledger records the file the build reads."""
        if self.rebox_from and self.topology is None:
            try:
                top = StageRun.input_for(ctx.workspace, resolve_in_ws(ctx, self.rebox_from),
                                         "topology")
            except StageRunError:
                return self
            return self.model_copy(update={"topology": top.path})
        ligands = []
        for c in self.ligands:
            itp = ctx.workspace.resolve(c.itp)
            found = (written_with(ctx.workspace, itp, "position_restraints")
                     if c.restraints is None and itp.is_file() else None)
            ligands.append(c.model_copy(update={"restraints": found}) if found else c)
        return self.model_copy(update={"ligands": ligands})


@tool(
    "system_build",
    report_params=('structure',
     'topology',
     'ligands',
     'forcefield',
     'water',
     'box_type',
     'distance_nm',
     'solvate',
     'neutralize',
     'concentration_mol_l',
     'positive_ion',
     'negative_ion'),
    description="Build a simulation system in one call: topology (pdb2gmx, or the one given), "
                "components placed, box, water, ions, index. Returns the final files, net charge "
                "and manifest; on a failure, every completed step's files and the failing log.",
    tags={"prep"},
    contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                "rebox_from": "structure",
                                "ligands": COMPONENT_KINDS},
                      reads={"atom_mapping": "data"},
                      produces=(Produces("structure", layout_of=lambda p: (
                          ("mapped", "atom_mapping") if p.get("rebox_from") else "new")),
                                Produces("topology"), Produces("index"),
                                Produces(kind_of=lambda ctx, p: "itp" if p.get("ligands")
                                         else None))),
)
def system_build(ctx: ToolContext, params: BuildParams) -> Observation:
    if params.rebox_from and params.topology is None:
        return failed("REBOX_TOPOLOGY_UNRESOLVED",
                      "no unambiguous unchanged topology is recorded for the source run",
                      "give topology: the parameters the source coordinates were run with")
    engine = adapter_with("build_system")
    if engine is None:
        return failed("BUILD_ENGINE_UNAVAILABLE", "no engine here builds a simulation system")
    return engine.build_system(ctx, params)
