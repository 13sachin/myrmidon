"""Structure tools: fetch a deposited structure, and select what it contributes to a system.

A deposited structure carries more than the system a study simulates: crystal waters,
buffer and cryo-protectant molecules, alternate locations, other copies of the chain.
GROMACS reads what it is given: pdb2gmx keeps the first alternate location of every atom
without saying so, and solvate refuses a box that already holds waters. The selection is
made here, once, on the deposit read whole (an mmCIF entry of any size, with chain ids of
any length), every count it drops reported, and the residues it changes listed."""

from __future__ import annotations

import httpx
from pydantic import BaseModel, Field, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract, Produces, new_atoms
from myrmidon.core.evidence import SelectedLigand, StructurePreparation
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import ToolContext, tool
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws, stage_output
from myrmidon.engines.registry import adapter_with
from myrmidon.engines.structure import (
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
from myrmidon.knowledge.residues import water_names
from myrmidon.knowledge.structures import ccd_facts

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
        filler = adapter_with("valence_form")
        try:
            lig = write_component(stage, code, entry, (
                lambda path, facts, ph=None: filler.valence_form(ctx, path, facts, ph))
                if filler else None)
        except ValueError as exc:
            return refused([selection_finding("STRUCTURE_EXCEEDS_PDB_FORMAT", str(exc),
                                               "supply a supported structure file", ["component"])])
        if lig is None:
            return refused([selection_finding(
                "COMPONENT_COORDINATES_ABSENT",
                f"no complete ideal coordinate table was available for component {code}",
                "supply the component's structure file", ["component"])])
        artifact = ArtifactRef.from_path(stage / lig["file"], "structure", root=ctx.workspace.root)
        return Observation(
            ok=True, summary=f"Fetched component {code}: {lig['atoms']} atoms at dictionary "
            "ideal coordinates, with bonds and ligand sidecar; the reference form is not "
            "a protonation assignment at the study's pH",
            source=f"ccd:{code}:ideal", artifacts=[artifact], ligands=[lig],
            n_atoms=lig["atoms"], findings=_ligand_findings([lig]),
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
            + ": their positions are modelled, not observed",
            suggestion="say so in the report"))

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
            suggestion="say so in the report; build_missing_atoms false keeps the residues "
            "as deposited"))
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
    filler = adapter_with("valence_form")
    ligands = write_instances(stage, instances, deposit.conect, facts, source.name, chain_ids,
                              (lambda path, entry, ph=None: filler.valence_form(
                                  ctx, path, entry, ph)) if filler else None,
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
    out = [Finding.read(f) for lig in ligands for f in lig.get("findings", [])]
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
            "no hydrogens: the protonation state is not in the file",
            suggestion="state the protonation and the net charge when each is parametrised"))
    return out


def _state_finding(lig: dict) -> Finding:
    """The facts of a ligand copy's state, each with where it comes from: as deposited, its
    contacts in the deposit when it was cut from one, the dictionary's reference form
    (``from_dictionary``), its heavy atoms with every valence filled (``add_by_valence``)
    and as Open Babel's pH model gives them at the reference pH (``add_at_ph``), and how
    the forms differ. Facts only: which form the study takes is the choice of whoever
    parametrises it."""
    state = lig["state"]
    ref, filled = state["dictionary"], state["by_valence"]
    at_ph = state.get("at_ph") or {"hydrogens": None, "reason": "not computed"}
    said = [f"{lig['label']} as deposited: {state['deposited']['heavy_atoms']} heavy atoms, "
            f"{state['deposited']['hydrogens']} hydrogens"]
    pocket = state.get("pocket_contacts")
    if pocket is not None:
        where = f"in the deposit {state['deposited']['source']}, as bound"
        if not pocket["looked_for"]:
            said.append(f"{where}: no contacts looked for, the copy has no atom other than "
                        "carbon")
        elif not pocket["contacts"]:
            said.append(f"{where}: no heteroatom of another residue within "
                        f"{pocket['cutoff_a']:g} A of the copy's heteroatoms")
        else:
            said.append(f"{where}, contacts <= {pocket['cutoff_a']:g} A: " + ", ".join(
                f"{c['ligand_atom']}-{c['partner']} {c['distance_a']:.2f} A ("
                + ("kept" if c["kept"] else "not in the selection") + ")"
                for c in pocket["contacts"]))
    if ref is None:
        said.append("the dictionary's reference form (from_dictionary): not looked up")
    else:
        charge = ref["reference_charge"]
        said.append(
            f"the dictionary's reference form (from_dictionary; not its protonation at the "
            f"study's pH): {ref['formula'] or 'formula not stated'}, "
            f"{'hydrogens not stated' if ref['hydrogens'] is None else ref['hydrogens']}"
            f"{'' if ref['hydrogens'] is None else ' hydrogens'} at reference charge "
            f"{'not stated' if charge is None else f'{int(charge):+d}'}; its atoms' charges "
            f"account for it: {ref['atom_charges']}")
    if filled["hydrogens"] is None:
        said.append("every valence filled (add_by_valence): not computed")
    elif filled["charge"] is None:
        said.append(f"every valence filled (add_by_valence): {filled['hydrogens']} hydrogens, "
                    f"charge not stated: {filled.get('reason')} ({filled['by']})")
    else:
        said.append(f"every valence filled (add_by_valence): {filled['hydrogens']} hydrogens "
                    f"at charge {filled['charge']:+d} ({filled['by']})")
    ph = at_ph.get("ph")
    model = (f"Open Babel's pH model at pH {ph:g} (add_at_ph, ph={ph:g}; a reference pH, "
             "one rule set)" if ph is not None else "Open Babel's pH model (add_at_ph)")
    said.append(f"{model}: not computed: {at_ph.get('reason') or 'not computed'}"
                if at_ph["hydrogens"] is None else
                f"{model}: {at_ph['hydrogens']} hydrogens at charge {at_ph['charge']:+d} "
                f"({at_ph['by']})")
    said.append(state["difference"]["says"])
    url = ((ref or {}).get("source") or {}).get("url")
    difference = state["difference"]
    return Finding(id="LIGAND_STATE_FACTS", message="; ".join(said),
                   sources=[url] if url else [],
                   details={"label": lig["label"], "forms": difference.get("forms"),
                            "not_computed": difference.get("not_computed"),
                            "pocket_contacts": (pocket or {}).get("contacts")})
