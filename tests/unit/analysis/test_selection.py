import pytest

from myrmidon.analysis.selection import SelectionFinding, index_selection, legacy, resolve
from myrmidon.core.artifacts import sha256_file
from myrmidon.core.manifest import (
    Component,
    Correspondence,
    FileRead,
    Manifest,
    ResidueLabel,
    SelectionDefinition,
    TemplateAtom,
)
from myrmidon.core.simulation import Subsystem
from myrmidon.core.workspace import Workspace

#: (resnr, resname, name, x, y, z): chain A's residue 57 reaches the first ligand, the second
#: water reaches it only across the periodic boundary of the 2 nm box
ATOMS = [
    (56, "ALA", "N", 1.2, 1.0, 1.0), (56, "ALA", "CA", 1.4, 1.0, 1.0),
    (57, "HIE", "N", 0.8, 1.0, 1.0), (57, "HIE", "CA", 0.45, 1.0, 1.0),
    (57, "GLY", "N", 1.0, 0.2, 1.0), (57, "GLY", "CA", 1.0, 0.4, 1.0),
    (1, "LIG", "C1", 0.05, 1.0, 1.0), (1, "LIG", "C2", 0.15, 1.0, 1.0),
    (1, "LIG", "C3", 0.25, 1.0, 1.0),
    (2, "LIG", "C1", 1.0, 1.6, 1.0), (2, "LIG", "C2", 1.1, 1.6, 1.0),
    (2, "LIG", "C3", 1.2, 1.6, 1.0),
    (3, "SOL", "OW", 1.0, 1.0, 1.6), (3, "SOL", "HW1", 1.05, 1.0, 1.6),
    (3, "SOL", "HW2", 0.95, 1.0, 1.6),
    (4, "SOL", "OW", 1.95, 1.0, 1.0), (4, "SOL", "HW1", 1.90, 1.0, 1.0),
    (4, "SOL", "HW2", 1.95, 1.3, 1.0),
]
GRO = ("x\n" + f"{len(ATOMS):5d}\n" + "".join(
    f"{r:5d}{rn:<5s}{an:>5s}{i + 1:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n"
    for i, (r, rn, an, x, y, z) in enumerate(ATOMS)) + "   2.0 2.0 2.0\n")


def _atoms(*rows):
    return [TemplateAtom(name=n, resname=rn, resnr=nr, charge=q) for rn, nr, n, q in rows]


@pytest.fixture
def system(tmp_path):
    """Two protein chains sharing a residue number, two copies of a ligand, two waters, as
    a manifest reads them, with the deposit's labels for the protein; and the study holding
    its structure, and a copy of it nothing relates to the system."""
    ws = Workspace.create(tmp_path / "study", "selection")
    stage = ws.stage("input")
    (stage / "conf.gro").write_text(GRO)
    (stage / "moved.gro").write_text(GRO.replace("x\n", "y\n", 1))
    lig = ResidueLabel(offset=0, resname="LIG", number=1)
    manifest = Manifest(
        files=[FileRead(role="structure", path="01_input/conf.gro",
                        sha256=sha256_file(stage / "conf.gro"))],
        n_atoms=18,
        templates={
            "Protein_chain_A": _atoms(("ALA", 56, "N", -0.30), ("ALA", 56, "CA", 0.30),
                                      ("HIE", 57, "N", -0.25), ("HIE", 57, "CA", 0.20)),
            "Protein_chain_B": _atoms(("GLY", 57, "N", 0.0), ("GLY", 57, "CA", 0.0)),
            "LIG": _atoms(("LIG", 1, "C1", 0.1), ("LIG", 1, "C2", 0.0), ("LIG", 1, "C3", 0.0)),
            "SOL": _atoms(("SOL", 1, "OW", -0.834), ("SOL", 1, "HW1", 0.417),
                          ("SOL", 1, "HW2", 0.417))},
        components=[
            Component(id="Protein_chain_A#1", molecule="Protein_chain_A", kind="protein",
                      index=1, start=1, atoms_per_copy=4, charge=-0.05, residues=[
                          ResidueLabel(offset=0, resname="ALA", number=56, label="A:ALA56"),
                          ResidueLabel(offset=2, resname="HIE", number=57, label="A:HIS57")]),
            Component(id="Protein_chain_B#1", molecule="Protein_chain_B", kind="protein",
                      index=1, start=5, atoms_per_copy=2, charge=0.0, residues=[
                          ResidueLabel(offset=0, resname="GLY", number=57, label="B:GLY57")]),
            Component(id="LIG#1", molecule="LIG", kind="ligand", index=1, start=7,
                      atoms_per_copy=3, charge=0.1, residues=[lig]),
            Component(id="LIG#2", molecule="LIG", kind="ligand", index=2, start=10,
                      atoms_per_copy=3, charge=0.1,
                      residues=[lig.model_copy(update={"number": 2})]),
            Component(id="SOL#1-2", molecule="SOL", kind="solvent", index=1, copies=2,
                      start=13, atoms_per_copy=3, charge=0.0)],
        groups={"protein": ["Protein_chain_A#1", "Protein_chain_B#1"],
                "solvent": ["SOL#1-2"], "ligand": ["LIG#1", "LIG#2"]},
        correspondence={"structure": Correspondence(status="verified"),
                        "deposit": Correspondence(status="verified")}).sealed()
    return manifest, ws


#: the named definitions a reference may name
POCKET = {"pocket": SelectionDefinition(of="protein", residues=["A:57"], numbering="deposit")}


@pytest.mark.parametrize("name,expected", [
    ("CB", True), ("HB2", True), ("OG", True), ("N", False), ("CA", False),
    ("C", False), ("O", False), ("H", False), ("HA", False), ("HA2", False),
    ("1HA", False), ("H1", False), ("OXT", False),
    ("HN", False), ("HT1", False), ("HT2", False), ("HT3", False),
])
def test_sidechain_filter_keeps_atoms_beyond_the_alpha_carbon(name, expected):
    from myrmidon.analysis.selection import keeps

    assert keeps(name, "sidechain") is expected


def _sidechain_system(resname="SER"):
    names = ["N", "CA", "HA", "CB", "HB1", "OG", "C", "O"]
    return Manifest(n_atoms=len(names), templates={"P": [
        TemplateAtom(name=n, resname=resname, resnr=1, charge=0) for n in names]},
        components=[Component(id="P#1", molecule="P", kind="protein", index=1,
            start=1, atoms_per_copy=len(names), residues=[
                ResidueLabel(offset=0, resname=resname, number=1, label=f"A:{resname}42A")])],
        groups={"protein": ["P#1"]},
        correspondence={"deposit": Correspondence(status="verified")}).sealed()


def test_inline_sidechain_uses_the_deposited_insertion_code():
    spec = SelectionDefinition.model_validate(
        {"of": "protein", "residues": ["A:42A"], "atoms": "sidechain"})
    assert resolve(_sidechain_system(), spec).atoms() == [4, 5, 6]


def _insertion_coded_system():
    """Trypsin's ALA 183, GLY 184A and TYR 184 in atom order (tests/fixtures/mimic_topology),
    two atoms each, numbered 1 to 3 by the structure."""
    rows = [("ALA", 1, "N"), ("ALA", 1, "CA"), ("GLY", 2, "N"), ("GLY", 2, "CA"),
            ("TYR", 3, "N"), ("TYR", 3, "CA")]
    return Manifest(n_atoms=len(rows), templates={"P": [
        TemplateAtom(name=n, resname=rn, resnr=nr, charge=0) for rn, nr, n in rows]},
        components=[Component(id="P#1", molecule="P", kind="protein", index=1, start=1,
            atoms_per_copy=len(rows), residues=[
                ResidueLabel(offset=0, resname="ALA", number=1, label="A:ALA183"),
                ResidueLabel(offset=2, resname="GLY", number=2, label="A:GLY184A"),
                ResidueLabel(offset=4, resname="TYR", number=3, label="A:TYR184")])],
        groups={"protein": ["P#1"]},
        correspondence={"deposit": Correspondence(status="verified")}).sealed()


@pytest.mark.parametrize("residue, atoms", [
    ("A:184A", [3, 4]), ("A:GLY184A", [3, 4]), ("A:184", [5, 6]), ("A:TYR184", [5, 6]),
], ids=["insertion_code", "insertion_code_named", "plain_number", "plain_number_named"])
def test_a_deposit_label_selects_its_own_residue_beside_an_insertion_code(residue, atoms):
    spec = SelectionDefinition.model_validate({"of": "protein", "residues": [residue]})
    assert resolve(_insertion_coded_system(), spec).atoms() == atoms


def test_proline_sidechain_carries_its_ring_finding():
    spec = SelectionDefinition.model_validate({"of": "protein", "atoms": "sidechain"})
    assert [f.id for f in resolve(_sidechain_system("PRO"), spec).findings] == [
        "SELECTION_SIDECHAIN_PROLINE"]


def test_glycine_sidechain_names_why_it_has_no_atoms():
    spec = SelectionDefinition.model_validate({"of": "protein", "atoms": "sidechain"})
    assert resolve(_sidechain_system("GLY"), spec).code == "SELECTION_SIDECHAIN_GLYCINE"


def test_missing_named_atom_reports_the_residues_atom_names():
    spec = SelectionDefinition.model_validate(
        {"of": "protein", "residues": ["A:42A"], "names": ["NZ"]})
    found = resolve(_sidechain_system(), spec)
    assert (found.code, found.candidates) == (
        "SELECTION_ATOM_UNKNOWN", ["C", "CA", "CB", "HA", "HB1", "N", "O", "OG"])


def _near(**within):
    return SelectionDefinition.model_validate(
        {"of": "solvent", "within": {"of": "LIG#1", "distance_nm": 0.3,
                                     "coordinates": "01_input/conf.gro", **within}})


def _of(**fields):
    return SelectionDefinition.model_validate(fields)


# (a reference or a definition, the atoms it denotes, their charge): a ligand copy is its own
# id; a residue number two chains share selects both, a deposit label one; a subset's charge
# is its own atoms' (fractional, and still a selection); a distance is measured once,
# periodic unless told, and a residue is taken whole when asked
RESOLVED = [
    ("LIG#2", [(10, 12)], 0.1),
    ("ligand", [(7, 12)], 0.2),
    ("SOL#2", [(16, 18)], 0.0),
    (_of(of="protein", residues=["57"]), [(3, 6)], -0.05),
    (_of(of="protein", residues=["A:57"], numbering="deposit"), [(3, 4)], -0.05),
    (_of(of="protein", residues=["A:HIS57"], numbering="deposit"), [(3, 4)], -0.05),
    (_of(of="protein", residues=["56-57", "57"]), [(1, 6)], -0.05),  # one atom, once
    (_near(include="residues"), [(16, 18)], 0.0),
    (_near(), [(16, 17)], -0.417),
    (_of(of="protein", within={"of": "LIG#1", "distance_nm": 0.25, "periodic": False,
                               "coordinates": "01_input/conf.gro", "include": "residues"}),
     [(3, 4)], -0.05),
    ("pocket", [(3, 4)], -0.05),
    ("PROTEIN", [(1, 6)], -0.05),  # a group in another case
]


@pytest.mark.parametrize("ref,spans,charge", RESOLVED)
def test_a_reference_denotes_one_set_of_atoms_and_their_charge(system, ref, spans, charge):
    manifest, ws = system
    found = resolve(manifest, ref, POCKET, ws)
    assert (found.spans, found.charge, found.manifest) == (spans, charge, manifest.digest)


# (a reference or a definition, why it denotes no atoms, what it could have meant): a
# molecule two copies share is an ambiguous alias; a residue inside a polymer names no
# component; a residue number the polymer lacks is said with those it has; a distance outside
# the box's image, or measured on a file nothing relates to the system's structure, selects
# nothing
ALL_IDS = ["Protein_chain_A#1", "Protein_chain_B#1", "LIG#1", "LIG#2", "SOL#1-2", "protein",
           "solvent", "ligand", "pocket"]
REFUSED = [
    ("LIG", "SELECTION_AMBIGUOUS", ["LIG#1", "LIG#2"]),
    ("ALA", "SELECTION_UNKNOWN", ALL_IDS),
    (_of(of="protein", residues=["99"]), "SELECTION_RESIDUE_ABSENT", ["56", "57", "57"]),
    (_near(periodic=False), "SELECTION_EMPTY", []),
    (_near(coordinates="01_input/moved.gro"), "SELECTION_COORDINATES_UNRELATED", []),
]


@pytest.mark.parametrize("ref,code,candidates", REFUSED)
def test_a_reference_that_denotes_no_one_set_of_atoms_says_why(system, ref, code, candidates):
    manifest, ws = system
    found = resolve(manifest, ref, POCKET, ws)
    assert isinstance(found, SelectionFinding)
    assert (found.code, found.candidates) == (code, candidates)


# (a schema 2 subsystem: its name and what it states, the atoms it denotes, their charge): by
# its name when the manifest has it, else its molecules, then its residue numbers
SUBSYSTEMS = [
    ("ligand", {"kind": "ligand", "resnames": ["LIG"]}, [(7, 12)], 0.2),
    ("receptor", {"kind": "protein", "molecules": ["Protein_chain_A"]}, [(1, 4)], -0.05),
    ("site", {"kind": "protein", "molecules": ["Protein_chain_A"], "resid": [57]}, [(3, 4)],
     -0.05),
]


@pytest.mark.parametrize("name,stated,spans,charge", SUBSYSTEMS)
def test_a_schema_2_subsystem_denotes_the_atoms_it_names(system, name, stated, spans, charge):
    manifest, ws = system
    found = legacy(manifest, name, Subsystem.model_validate(stated), ws)
    assert (found.spans, found.charge) == (spans, charge)


def test_a_schema_2_subsystem_named_by_its_chain_is_refused(system):
    """The manifest carries no chain."""
    manifest, ws = system
    found = legacy(manifest, "peptide", Subsystem.model_validate(
        {"kind": "protein", "molecules": ["Protein_chain_B"], "chains": ["B"]}), ws)
    assert found.code == "SELECTION_LEGACY_CHAIN"


def test_a_distance_selection_records_the_coordinates_it_was_measured_on(system):
    manifest, ws = system
    found = resolve(manifest, _near(), POCKET, ws)
    assert (found.coordinates["frame"], found.coordinates["sha256"]) == (
        0, sha256_file(ws.root / "01_input" / "conf.gro"))


def test_mdanalysis_reads_the_atoms_by_their_zero_based_index(system):
    mda = pytest.importorskip("MDAnalysis")
    manifest, ws = system
    found = resolve(manifest, "ligand", POCKET, ws)
    u = mda.Universe(str(ws.root / "01_input" / "conf.gro"))
    assert [int(i) + 1 for i in u.select_atoms(index_selection(found.spans)).indices] == \
        found.atoms()


def test_prepqm_is_given_each_span_by_its_one_based_ids(system):
    from myrmidon.engines.mimic.partition import atom_selections

    manifest, ws = system
    found = resolve(manifest, "ligand", POCKET, ws)
    ids = {int(w) for cmd in atom_selections(found.spans) for w in cmd.split() if w.isdigit()}
    assert ids == {a for span in found.spans for a in span}


def test_an_index_group_resolves_to_its_atoms(system):
    """A researcher's index group of atoms no component bounds denotes those atoms."""
    manifest, ws = system
    indexed = manifest.model_copy(update={"index_groups": {"QMatoms": [(3, 4), (7, 9)]}})
    assert resolve(indexed.sealed(), "QMatoms", ws=ws).spans == [(3, 4), (7, 9)]


def test_boundary_endpoints_are_pinned_with_other_mandate_references():
    from myrmidon.analysis.selection import references
    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.core.simulation import SimulationSpec

    mandate = SimulationSpec.model_validate({"stages": [{"name": "qm",
                                                         "kind": "single_point_calculation",
        "regime": "qmmm", "qm_region": {"components": ["solute"], "boundaries": [{
            "core": {"of": "protein", "residue": "A:42", "name": "CB"},
            "cap": {"of": "protein", "residue": "A:42", "name": "CA"}}]}}]})
    assert references(mandate) == ["solute",
        SelectionDefinition(of="protein", residues=["A:42"], names=["CB"]),
        SelectionDefinition(of="protein", residues=["A:42"], names=["CA"])]


# (the pinned file edited after the protocol pinned it, how, whether the manifest and the
# ligand's atoms are read from their pins): a pin whose bytes changed or are gone is read as
# nothing, never resolved again from the definition
PINNED = [(None, None, True, True), ("manifest", "changed", False, True),
          ("ligand", "changed", True, False), ("ligand", "deleted", True, False)]


@pytest.mark.parametrize("pin,edit,manifest_read,ligand_read", PINNED)
def test_a_pinned_reference_is_read_only_as_its_pin_holds_it(system, pin, edit, manifest_read,
                                                             ligand_read):
    from types import SimpleNamespace

    from myrmidon.analysis.selection import protocol_manifest, protocol_selection
    from myrmidon.core.simulation import (
        SimulationSpec,
        SystemSpec,
        pin_manifest,
        pin_selection,
    )

    manifest, ws = system
    pins = {"manifest": pin_manifest(ws, manifest),
            "ligand": pin_selection(ws, resolve(manifest, "ligand"))}
    spec = SimulationSpec(system=SystemSpec(manifest=pins["manifest"],
                                            resolved={"ligand": pins["ligand"]}))
    if pin is not None:
        path = ws.resolve(pins[pin].path)
        path.write_text(path.read_text() + " ")
        path.unlink(missing_ok=edit != "deleted")
    ctx = SimpleNamespace(workspace=ws)
    assert (protocol_manifest(ctx, spec) is not None,
            not isinstance(protocol_selection(ctx, spec, "ligand"), SelectionFinding)) == (
        manifest_read, ligand_read)


def _donor_system(where, hydrogens, beside, unknown):
    """A donor carbon C4 bonded to ``hydrogens`` and the two atoms ``beside`` it, with a ring
    nitrogen, and an acceptor carbon in a second molecule 0.3 nm above the ring's plane, on
    the side of H41: the topology, the structure and the manifest read of them, which
    states no element for the atom named ``unknown``."""

    at = {"N1": (1.00, 1.24, 1.00), beside[0]: (0.88, 1.07, 1.00), "C4": (1.00, 1.00, 1.00),
          beside[1]: (1.12, 1.07, 1.00), "H41": (1.00, 0.94, 1.09), "H42": (1.00, 0.94, 0.91),
          "CS": (1.00, 0.85, 1.30)}
    donor = ["N1", beside[0], "C4", beside[1], *hydrogens]
    rows = [(1, "COF", name) for name in donor] + [(2, "SUB", "CS")]
    topology, structure = where / "topol.top", where / "conf.gro"
    topology.write_text(
        "[ moleculetype ]\nCOF 3\n[ atoms ]\n"
        + "".join(f"{i} x 1 COF {name} {i} 0.0 1.0\n" for i, name in enumerate(donor, 1))
        + "[ bonds ]\n1 2 1\n2 3 1\n3 4 1\n"
        + "".join(f"3 {i} 1\n" for i in range(5, len(donor) + 1))
        + "[ moleculetype ]\nSUB 3\n[ atoms ]\n1 x 1 SUB CS 1 0.0 1.0\n"
        "[ system ]\ndonor and acceptor\n[ molecules ]\nCOF 1\nSUB 1\n")
    structure.write_text(
        f"donor and acceptor\n{len(rows):5d}\n"
        + "".join(f"{res:5d}{resname:<5}{name:>5}{i:5d}" + "".join(f"{x:8.3f}" for x in at[name])
                  + "\n" for i, (res, resname, name) in enumerate(rows, 1))
        + "   3.00000   3.00000   3.00000\n")
    manifest = Manifest(
        n_atoms=len(rows), closure_verified=True,
        templates={"COF": [TemplateAtom(name=name, resname="COF", resnr=1, charge=0.0,
                                        element=None if name == unknown else name[0])
                           for name in donor],
                   "SUB": [TemplateAtom(name="CS", resname="SUB", resnr=1, charge=0.0,
                                        element="C")]},
        components=[Component(id="COF#1", molecule="COF", kind="cofactor", index=1, start=1,
                              atoms_per_copy=len(donor), charge=0.0),
                    Component(id="SUB#1", molecule="SUB", kind="ligand", index=1,
                              start=len(donor) + 1, atoms_per_copy=1, charge=0.0)],
        groups={"cofactor": ["COF#1"], "substrate": ["SUB#1"]},
        correspondence={"structure": Correspondence(status="verified"),
                        "deposit": Correspondence(status="absent")})
    return topology, structure, manifest


_RING = ("C3", "C5")
_PLANE = ["cofactor C3", "cofactor C5", "cofactor N1"]

# (the donor carbon's hydrogens, the two atoms beside it, the atom the manifest states no
# element for, what the roles state beyond a hydride from C4 to the acceptor; the refusal's
# reason, else the hydrogen transferred, the donor's other hydrogens and the side of the
# donor plane the acceptor faces). A reduced dihydropyridine carbon gives the hydrogen
# facing the acceptor; an oxidized one, bonded to one hydrogen and two carbons, gives none
# as a hydride, though it relays a proton, and a carbon between two oxygens is left to its
# one hydrogen; a bonded atom of no stated element is not read as one by its name
ROLES = [
    (["H41", "H42"], _RING, "", {"donor_plane": _PLANE}, (None, 5, [6], 1)),
    (["H41", "H42"], _RING, "", {"donor_plane": [_PLANE[1], _PLANE[0], _PLANE[2]]},
     (None, 5, [6], -1)),
    (["H41", "H42"], _RING, "", {"proton": "cofactor H42"}, (None, 6, [5], None)),
    (["H41"], _RING, "", {}, ("oxidized_or_unsaturated_carbon_donor", None, None, None)),
    (["H41"], _RING, "", {"kind": "proton_relay"}, (None, 5, [], None)),
    (["H41"], ("O1", "O2"), "", {}, (None, 5, [], None)),
    ([], _RING, "", {}, ("missing_transferable_hydrogen", None, None, None)),
    ([], _RING, "", {"kind": "nucleophilic_attack"}, (None, None, [], None)),
    (["H41", "H42"], _RING, "", {"proton": "cofactor N1"},
     ("proton_not_bonded_to_donor", None, None, None)),
    (["H41", "H42"], _RING, "", {"acceptor": "substrate CX"},
     ("endpoint_unresolved", None, None, None)),
    (["H41", "H42"], _RING, "H42", {}, ("connectivity_unread", None, None, None)),
]


@pytest.mark.parametrize("hydrogens,beside,unknown,stated,expected", ROLES)
def test_reaction_roles_resolve_to_the_hydrogen_the_topology_bonds_to_the_donor(
        ctx, tmp_path, hydrogens, beside, unknown, stated, expected):
    from myrmidon.analysis.selection import resolve_reaction_roles
    from myrmidon.core.simulation import ReactionRoleSpec

    topology, structure, manifest = _donor_system(tmp_path, hydrogens, beside, unknown)

    found = resolve_reaction_roles(ctx, topology, structure, manifest, ReactionRoleSpec(
        **{"kind": "hydride_transfer", "donor": "cofactor C4", "acceptor": "substrate CS",
           **stated}))

    refused = getattr(found, "id", None)
    assert (refused, getattr(found, "details", {}).get("reason"),
            getattr(found, "transferable_hydrogen", None),
            getattr(found, "spectator_hydrogens", None),
            getattr(found, "reacting_face", None)) == (
        "REACTION_ROLE_UNRESOLVED" if expected[0] else None, *expected)
