import pytest

from myrmidon.analysis.selection import resolve
from myrmidon.core.mandate import Deliverable, Mandate
from myrmidon.core.manifest import Component, Manifest, TemplateAtom
from myrmidon.knowledge.observables import compile_deliverable, property_named


def _atoms(resname, *names):
    return [TemplateAtom(name=n, resname=resname, resnr=1, charge=0.0) for n in names]


#: two protein chains and a ligand
TEMPLATES = {"Protein_chain_A": _atoms("ALA", "N", "CA", "C", "H"),
             "Protein_chain_B": _atoms("GLY", "N", "CA", "C", "O"),
             "JZ4": _atoms("JZ4", "C1", "C2", "H1")}
MANIFEST = Manifest(n_atoms=11, templates=TEMPLATES, components=[
    Component(id=f"{m}#1", molecule=m, kind=k, index=1, start=start,
              atoms_per_copy=len(TEMPLATES[m]))
    for m, k, start in (("Protein_chain_A", "protein", 1), ("Protein_chain_B", "protein", 5),
                        ("JZ4", "ligand", 9))]).sealed()
#: the atoms each side of a deliverable names; ``pocket`` resolved to none
SIDES = {"receptor": resolve(MANIFEST, "Protein_chain_A#1"),
         "peptide": resolve(MANIFEST, "Protein_chain_B#1"),
         "ligand": resolve(MANIFEST, "JZ4"), "pocket": resolve(MANIFEST, "pocket")}
BACKBONE = "name N CA C O P O5' C5' C3' O3'"


def _compiled(deliverable):
    return compile_deliverable(Mandate(question="q"), Deliverable(name="d", **deliverable),
                               SIDES, MANIFEST)


# (the deliverable, a parameter it compiles to). Each side is the atoms its reference resolved
# to, by their ordinals 0-based, held to one atom filter; a superposed ligand by its heavy
# atoms on the receptor's backbone from the stage's first frame
COMPILED = [
    ({"property": "min_distance", "target": "peptide", "reference": "receptor"},
     ("selection2", "index 0:3 and not name H*")),
    ({"property": "rmsd", "target": "peptide", "atoms": "backbone"},
     ("selection", f"index 4:7 and {BACKBONE}")),
    ({"property": "thermodynamics"}, ("terms", ["Temperature", "Pressure", "Density",
                                                "Potential"])),
    ({"property": "rmsd", "target": "ligand", "atoms": "heavy",
      "align_to": {"subsystem": "receptor", "atoms": "backbone"}},
     ("fit_selection", f"index 0:3 and {BACKBONE}")),
    ({"property": "rmsd", "target": "ligand", "atoms": "heavy",
      "align_to": {"subsystem": "ligand", "atoms": "heavy"}},
     ("fit_selection", "index 8:10 and not name H*")),
    ({"property": "rmsd", "target": "ligand", "atoms": "heavy"}, ("reference_frame", 0)),
    ({"property": "min_distance", "target": "ligand", "reference": "receptor",
      "atoms": "heavy"}, ("selection", "index 8:10 and not name H*")),
]


@pytest.mark.parametrize("deliverable,compiles", COMPILED)
def test_a_deliverable_compiles_to_the_measurement_of_the_atoms_it_names(deliverable, compiles):
    out = _compiled(deliverable)
    key, value = compiles
    assert (out.problems, out.params[key]) == ([], value)


# a filter a side has no atoms for, a reference that resolved to none, a frame the harness
# does not keep, and a measurement it cannot make are each said
UNMEASURABLE = [
    {"property": "rmsd", "target": "ligand", "atoms": "backbone"},
    {"property": "rmsd", "target": "pocket"},
    {"property": "rmsd", "target": "ligand", "reference_frame": "minimised"},
    {"property": "pair_distance", "target": "ligand"},
]


@pytest.mark.parametrize("deliverable", UNMEASURABLE)
def test_a_deliverable_that_cannot_be_measured_as_stated_says_why(deliverable):
    assert len(_compiled(deliverable).problems) == 1


@pytest.mark.parametrize("align_to,noted", [("ligand", True), ("receptor", False)])
def test_a_ligand_superposed_on_itself_is_measured_as_its_change_of_shape(align_to, noted):
    out = _compiled({"property": "rmsd", "target": "ligand", "atoms": "heavy",
                     "align_to": {"subsystem": align_to, "atoms": "heavy"}})
    assert bool(out.notes) is noted


# (a property's name, the property it means): itself, or the one its extractor calls so
@pytest.mark.parametrize("name,meant", [("min_distance", "min_distance"),
                                        ("mindist", "min_distance"), ("rmsd", "rmsd"),
                                        ("unknown", "unknown")])
def test_a_property_named_by_its_extractors_word_is_the_one_meant(name, meant):
    assert property_named(name) == meant
