"""The simulation protocol as typed physics: what a stage, a Hamiltonian, a selection and a
seed accept, and the protocol a study reads from its own file or an older mandate."""

import pytest

from myrmidon.core.manifest import SelectionDefinition
from myrmidon.core.simulation import Hamiltonian, Subsystem

# (a Hamiltonian as a call writes it, the MM method it names — "" left to the topology)
HAMILTONIANS = [("mm", ""), (" MM ", ""), ("classical", ""), ("amber", "amber"),
                ({"mm": "amber"}, "amber"), ({"mm": "amber99sb-ildn"}, "amber99sb-ildn")]


@pytest.mark.parametrize("given,mm", HAMILTONIANS)
def test_a_hamiltonian_named_in_a_word_is_read_as_its_method(given, mm):
    assert Hamiltonian.model_validate(given).mm == mm


# (a selection's residues as a call writes them, as read): a number or a range, as words
@pytest.mark.parametrize("given", [["1"], ["1-163"], ["A:57", "A:HIS57"]])
def test_a_selections_residues_are_read_as_written(given):
    assert SelectionDefinition.model_validate({"of": "protein", "residues": given}).residues \
        == given


# (a schema 2 subsystem's residue numbers as a model writes them, as read): a range as
# "first-last" or a pair of numbers inside the list; a flat pair is two residues
RESID = [([[1, 163]], ["1-163"]), (7, [7]), ([1, 163], [1, 163]), ("5-9", ["5-9"])]


@pytest.mark.parametrize("given,read", RESID)
def test_a_subsystems_residue_numbers_are_read_as_numbers_or_ranges(given, read):
    assert Subsystem.model_validate({"kind": "protein", "resid": given}).resid == read


def test_qm_region_accepts_an_inline_residue_selection():
    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.core.simulation import QMRegion

    region = QMRegion.model_validate({"components": ["ligand", {
        "of": "protein", "residues": ["A:42A"], "atoms": "sidechain"}]})
    assert region.components[1] == SelectionDefinition(
        of="protein", residues=["A:42A"], atoms="sidechain")


@pytest.mark.parametrize("destinations,valid", [
    (["input.inp", "run.tpr", "data/one.psp", "data/two.psp"], True),
    (["../input.inp"], False), (["/input.inp"], False), (["a\\b"], False),
    (["a//b"], False), (["a/./b"], False), (["."], False), ([""], False),
    (["same", "same"], False), (["a", "a/b"], False),
])
def test_supplied_destinations(destinations, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.simulation import StageSeed

    with nullcontext() if valid else pytest.raises(ValidationError):
        StageSeed(files=[{"source": "source", "destination": name, "role": "companion"}
                         for name in destinations])



@pytest.mark.parametrize("fields", [{"steps": 10}, {"ensemble": "NVE"},
                                     {"starts_from": "previous"}, {"parameters_from": "other"},
                                     {"qm_region": {"components": ["solute"], "charge": 0}}])
def test_a_compiled_seed_does_not_silently_transform_its_bundle(fields):
    from pydantic import ValidationError

    from myrmidon.core.simulation import Stage

    stage = {"name": "supplied", "kind": "task", "regime": "qmmm", "seed": {"files": [
        {"source": "a", "destination": "a", "role": "cpmd_input"},
        {"source": "b", "destination": "b", "role": "tpr"}]}}
    with pytest.raises(ValidationError):
        Stage.model_validate({**stage, **fields, "kind": "molecular_dynamics" if "steps" in fields
                              or "ensemble" in fields else "task"})



def test_empty_boundary_schema_preserves_legacy_body_and_explicit_pairs_roundtrip():
    from myrmidon.core.simulation import QMRegion

    region = QMRegion(components=["solute"], charge=0)
    assert "boundaries" not in region.model_dump(mode="json")
    pair = {"core": {"of": "fragment", "name": "CB"},
            "cap": {"of": "fragment", "name": "CA"}}
    specified = QMRegion(components=["solute"], boundaries=[pair])
    assert specified.model_dump(mode="json")["boundaries"] == [
        {key: {**value, "residue": ""} for key, value in pair.items()}]
    assert specified.charge is None and specified.multiplicity is None


DECK = {"source": "run.mdp", "destination": "run.mdp", "role": "mdp"}
TPR = {"source": "run.tpr", "destination": "run.tpr", "role": "tpr"}


# (a stage's kind, its seed's files, what else it carries; whether a mandate can hold it)
@pytest.mark.parametrize("kind, files, extra, valid", [
    ("task", [DECK], {}, True),
    ("energy_minimization", [DECK, {**DECK, "destination": "x.dat", "role": "companion"}], {},
     True),
    ("task", [{**DECK, "role": "companion"}], {}, False),
    ("energy_minimization", [DECK, {**DECK, "destination": "other.mdp"}], {}, False),
    ("task", [DECK, TPR], {}, False),
    ("task", [TPR], {}, True),
    ("task", [TPR, {**DECK, "role": "cpmd_input", "destination": "a.inp"}],
     {"regime": "qmmm", "qm_region": {"components": ["ligand"]}}, False),
    ("task", [TPR], {"regime": "qmmm"}, False),
    ("task", [TPR, {**DECK, "role": "cpmd_input", "destination": "a.inp"}], {}, False),
    ("single_point_calculation", [TPR], {"temperature_k": 300}, False),
], ids=["task_with_deck", "deck_and_companion", "task_without_deck", "two_decks_of_one_engine",
        "an_mdp_beside_its_tpr", "compiled_tpr", "a_qm_region_beside_a_compiled_seed",
        "coupled_regime_without_a_cpmd_input", "classical_regime_with_a_cpmd_input",
        "a_term_its_files_state"])
def test_a_seed_states_one_deck_per_engine_and_a_compiled_one_its_own_system(kind, files,
                                                                              extra, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.simulation import Stage

    with nullcontext() if valid else pytest.raises(ValidationError):
        Stage.model_validate({"name": "s", "kind": kind, "seed": {"files": files}, **extra})



@pytest.mark.parametrize("lmax", [{"C": "p"}, {"C": "X"}])
def test_an_lmax_cpmd_reads_as_no_channel_is_refused(lmax):
    """CPMD reads the channel letter case-sensitively: a lowercase one is no channel."""
    from pydantic import ValidationError

    from myrmidon.core.simulation import QM

    with pytest.raises(ValidationError):
        QM(method="blyp_mt", pseudopotential_lmax=lmax)



# (the mandate file an older study holds, what its restraint named by target alone holds):
# a schema 3 mandate wrote out heavy atoms; a schema 2 one kept the topology's switches
LEGACY = [(2, None), (3, "heavy")]


@pytest.mark.parametrize("schema,restrained", LEGACY)
def test_an_older_study_reads_its_protocol_from_its_mandate(ws_ctx, schema, restrained):
    import yaml

    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.workspace import MANDATE_FILE

    (ws_ctx.workspace.root / MANDATE_FILE).write_text(yaml.safe_dump({
        "schema": schema, "question": "q",
        "system": {"hamiltonian": {"mm": "amber"}},
        "method": {"stages": [
            {"name": "em", "kind": "minimize", "restraints": ["protein"]},
            {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVE", "steps": 10}]},
        "deliverables": [{"name": "pose", "property": "rmsd", "target": "protein",
                          "over": "md", "reference_frame": "minimised"}]}))
    spec = read_protocol(ws_ctx.workspace)
    assert ([s.kind for s in spec.stages], spec.stages[0].restraints[0].atoms,
            spec.hamiltonian.mm, spec.observables["pose"].reference_state.stage) == (
        ["energy_minimization", "molecular_dynamics"], restrained, "amber", "em")


def test_a_protocol_file_is_read_back_as_written_and_stands_over_the_mandate(ws_ctx):
    from myrmidon.core.observable import Observable
    from myrmidon.core.simulation import (
        SimulationSpec,
        Stage,
        read_protocol,
        write_protocol,
    )
    from myrmidon.core.workspace import MANDATE_FILE

    (ws_ctx.workspace.root / MANDATE_FILE).write_text(
        "schema: 3\nquestion: q\nmethod: {stages: [{name: other, kind: energy_minimization}]}\n")
    written = write_protocol(ws_ctx.workspace, SimulationSpec(
        hamiltonian=Hamiltonian(mm="amber"),
        stages=[Stage(name="em", kind="energy_minimization", restraints=["protein"])],
        observables={"energy": Observable(property="potential_energy", over="em")}))
    assert read_protocol(ws_ctx.workspace) == written
