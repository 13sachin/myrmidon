import re

import pytest

from myrmidon.core.mandate import (
    Decision,
    Decisions,
    Deliverable,
    Hamiltonian,
    Mandate,
    Proposal,
    Subsystem,
    choices,
    deliverable_words,
)
from myrmidon.core.manifest import SelectionDefinition

#: a mandate of schema 1, as the harness wrote it
SCHEMA_1 = {"schema": 1, "question": "q",
            "system": {"description": "", "files": [
                {"path": "01_input/topol.top", "kind": "topology", "sha256": "a" * 64}]},
            "method": {"protocol": "", "stages": ["minimise", "NPT 200 ps"]},
            "decisions": {"yours": [{"said": "300 K", "target": "gromacs.npt",
                                     "keys": {"ref_t": 300}}], "proposed": []},
            "deliverables": [{"name": "density", "tool": "observable_measure", "over": "npt"}],
            "cost": {"estimate_core_h": 1.0, "ceiling_core_h": 10.0},
            "recovery": {"reruns": 1, "model_fixes": 2, "deadline_h": None},
            "status": "ready", "questions": [], "revision": 1, "reason": ""}


def test_a_schema_1_mandates_stages_are_read_as_its_words():
    mandate = Mandate.model_validate({**SCHEMA_1, "digest": "d"})
    assert mandate.method.described == ["minimise", "NPT 200 ps"]


def test_a_schema_1_mandate_hashes_as_it_was_written():
    assert Mandate.model_validate({**SCHEMA_1, "digest": "d"}).body() == SCHEMA_1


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


# (a lock as written, as read): a lock of nothing on a list field is the empty list
LOCKS = [({"production.restraints": None}, {"production.restraints": []}),
         ({"production.duration_ps": 1000}, {"production.duration_ps": 1000})]


@pytest.mark.parametrize("given,read", LOCKS)
def test_a_lock_of_nothing_on_a_list_field_is_the_empty_list(given, read):
    assert Decision.model_validate({"said": "x", "locks": given}).locks == read


# (the statistics it reports, what its stage writes for it, how its line ends)
@pytest.mark.parametrize("statistics,sampled,ends", [
    (["mean"], "6 trajectory frames, one every 2 ps",
     "over md: mean; 6 trajectory frames, one every 2 ps"),
    ([], "6 trajectory frames, one every 2 ps", "over md: 6 trajectory frames, one every 2 ps"),
    (["mean"], "", "over md: mean")])
def test_a_deliverables_line_states_what_its_stage_writes_for_it(statistics, sampled, ends):
    d = Deliverable(name="d", property="rmsd", target="ligand", over="md", statistics=statistics)
    assert deliverable_words(d, sampled).endswith(ends)


def test_the_approval_lists_each_proposed_choice_one_line_the_charge_first():
    proposed = [Proposal(what="2 fs time step with h-bond constraints", source="protocol"),
                Proposal(what="the ligand at net charge -1",
                         keys={"net_charge": -1}, target="ligand_parametrize",
                         source="its carboxylate deprotonated at pH 7")]
    assert choices(Decisions(proposed=proposed)) == [
        "2 choices made for you:",
        "  the ligand at net charge -1  (its carboxylate deprotonated at pH 7)",
        "  2 fs time step with h-bond constraints  (protocol)"]


def test_an_approval_states_its_ceiling_as_the_most_it_allows():
    from myrmidon.core.mandate import Cost, Spend, cost_words

    words = cost_words(Cost(ceiling_core_h=50.0), Spend(used=1.5, in_flight=0.0))
    assert re.search(r"at most ([0-9.]+) core-h", words)[1] == "50"


def test_a_choice_without_a_basis_says_so_at_approval():
    proposed = Proposal(what="the ligand prepared at net charge 0", event="ev-1")
    assert choices(Decisions(proposed=[proposed])) == [
        "1 choice made for you:", "  the ligand prepared at net charge 0",
        "    no basis stated"]


def test_a_mandate_approved_before_keeps_its_digest():
    """A mandate written before proposals could carry an event or references
    (fixtures/mandate/README.md)."""
    from pathlib import Path

    import yaml

    from myrmidon.core.mandate import compute_digest

    text = (Path(__file__).parents[2] / "fixtures" / "mandate" / "approved_mandate.yaml")
    mandate = Mandate.model_validate(yaml.safe_load(text.read_text()))
    assert compute_digest(None, mandate) == mandate.digest


def test_approval_shows_the_preparation_held_by_a_researcher_decision():
    from myrmidon.core.mandate import Decision, proposal_lines

    prepared = Proposal(what="LIG prepared with 12 hydrogens", event="ev-prepared",
                        source="the supplied form")
    decisions = Decisions(yours=[Decision(said="use this form", preparations=[prepared])])
    assert choices(decisions) == [
        'Prepared forms held by your decision: "use this form"', *proposal_lines(prepared)]


@pytest.mark.parametrize("regimes,blocked", [(["qmmm"], True), (["mm", "qmmm"], False)])
def test_fresh_solvent_requires_a_classical_first_stage(regimes, blocked):
    from myrmidon.core.mandate import Mandate, solvent_findings
    from myrmidon.core.manifest import FileRead, Manifest, SolventReplacement

    mandate = Mandate.model_validate({"question": "equilibrate", "method": {"stages": [
        {"name": f"stage{i}", "kind": "dynamics", "regime": regime, "ensemble": "NVE",
         "steps": 10, "qm_region": {"components": ["solute"], "charge": 0}}
        for i, regime in enumerate(regimes)]}})
    manifest = Manifest(solvent_replacement=SolventReplacement(
        mapping=FileRead(role="atom_mapping", path="mapping.json", sha256="abc")))
    assert [f.id for f in solvent_findings(mandate, manifest)] == (
        ["SYSTEM_SOLVENT_NOT_EQUILIBRATED"] if blocked else [])


def test_approval_shows_the_recorded_method_evidence():
    from myrmidon.core.mandate import System, render

    evidence = "light: covers H,C; compatible; cutoff 70 Ry (tutorial)"
    mandate = Mandate(question="q", system=System(hamiltonian=Hamiltonian(
        qm={"method": "light"}, evidence=[evidence])))
    assert evidence in render(mandate)
def test_qm_region_accepts_an_inline_residue_selection():
    from myrmidon.core.mandate import QMRegion
    from myrmidon.core.manifest import SelectionDefinition

    region = QMRegion.model_validate({"components": ["ligand", {
        "of": "protein", "residues": ["A:42A"], "atoms": "sidechain"}]})
    assert region.components[1] == SelectionDefinition(
        of="protein", residues=["A:42A"], atoms="sidechain")


def test_pair_deliverable_line_names_the_property_and_atoms():
    from myrmidon.core.mandate import Deliverable, deliverable_words

    item = Deliverable(name="contact", property="pair_distance", over="production",
        pairs={"contact": [{"of": "ligand", "name": "N1"},
                           {"of": "protein", "residue": "A:42A", "name": "OG"}]})
    assert deliverable_words(item) == (
        "pair_distance of contact: ligand N1 to protein A:42A OG, over production")


@pytest.mark.parametrize("destinations,valid", [
    (["input.inp", "run.tpr", "data/one.psp", "data/two.psp"], True),
    (["../input.inp"], False), (["/input.inp"], False), (["a\\b"], False),
    (["a//b"], False), (["a/./b"], False), (["."], False), ([""], False),
    (["same", "same"], False), (["a", "a/b"], False),
])
def test_supplied_destinations(destinations, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.mandate import StageSeed

    with nullcontext() if valid else pytest.raises(ValidationError):
        StageSeed(files=[{"source": "source", "destination": name, "role": "companion"}
                         for name in destinations])


@pytest.mark.parametrize("changed,destination,role,unchanged", [
    ("original", "input.inp", "cpmd_input", True),
    ("pin", "input.inp", "cpmd_input", False),
    ("original", "other.inp", "cpmd_input", False),
    ("original", "input.inp", "companion", False),
])
def test_a_seeds_identity_is_its_pinned_bytes_and_places(ws_ctx, changed, destination, role,
                                                         unchanged):
    from myrmidon.core.mandate import Mandate, compute_digest, pin_file

    ws = ws_ctx.workspace
    original = ws.root / "original"
    original.write_bytes(b"supplied bytes")
    pin = pin_file(ws, "native.inp", original.read_bytes())
    mandate = Mandate.model_validate({"question": "q", "method": {"stages": [{
        "name": "run", "kind": "task", "regime": "qmmm", "seed": {"files": [
            {"source": "original", "destination": "input.inp", "role": "cpmd_input",
             "pin": pin.model_dump()}, {"source": "t", "destination": "run.tpr",
                                        "role": "tpr", "pin": pin.model_dump()}]}}]}})
    digest = compute_digest(ws, mandate)
    seed = mandate.method.stages[0].seed
    seed.files[0].role = role
    seed.files[0].destination = destination
    {"original": original, "pin": ws.resolve(pin.path)}[changed].write_bytes(b"changed bytes")
    assert (compute_digest(ws, mandate) == digest) == unchanged


@pytest.mark.parametrize("fields", [{"steps": 10}, {"ensemble": "NVE"},
                                     {"starts_from": "previous"}, {"parameters_from": "other"},
                                     {"qm_region": {"components": ["solute"], "charge": 0}}])
def test_a_compiled_seed_does_not_silently_transform_its_bundle(fields):
    from pydantic import ValidationError

    from myrmidon.core.mandate import Stage

    stage = {"name": "supplied", "kind": "task", "regime": "qmmm", "seed": {"files": [
        {"source": "a", "destination": "a", "role": "cpmd_input"},
        {"source": "b", "destination": "b", "role": "tpr"}]}}
    with pytest.raises(ValidationError):
        Stage.model_validate({**stage, **fields, "kind": "dynamics" if "steps" in fields
                              or "ensemble" in fields else "task"})


def test_a_missing_seed_pin_changes_approval_identity(ws_ctx):
    from myrmidon.core.mandate import compute_digest, pin_file, pinned_changes

    pin = pin_file(ws_ctx.workspace, "supplied.mdp", b"supplied")
    mandate = Mandate(question="q", method={"stages": [{"name": "supplied", "kind": "task",
        "seed": {"files": [{"source": "a", "destination": "a", "role": "mdp", "pin": pin}]}}]})
    digest = compute_digest(ws_ctx.workspace, mandate)
    ws_ctx.workspace.resolve(pin.path).unlink()
    assert compute_digest(ws_ctx.workspace, mandate) != digest
    assert pinned_changes(ws_ctx.workspace, mandate)


def test_empty_boundary_schema_preserves_legacy_body_and_explicit_pairs_roundtrip():
    from myrmidon.core.mandate import QMRegion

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
    ("minimize", [DECK, {**DECK, "destination": "x.dat", "role": "companion"}], {}, True),
    ("task", [{**DECK, "role": "companion"}], {}, False),
    ("minimize", [DECK, {**DECK, "destination": "other.mdp"}], {}, False),
    ("task", [DECK, TPR], {}, False),
    ("task", [TPR], {}, True),
    ("task", [TPR, {**DECK, "role": "cpmd_input", "destination": "a.inp"}],
     {"regime": "qmmm", "qm_region": {"components": ["ligand"]}}, False),
    ("task", [TPR], {"regime": "qmmm"}, False),
    ("task", [TPR, {**DECK, "role": "cpmd_input", "destination": "a.inp"}], {}, False),
    ("single_point", [TPR], {"temperature_k": 300}, False),
], ids=["task_with_deck", "deck_and_companion", "task_without_deck", "two_decks_of_one_engine",
        "an_mdp_beside_its_tpr", "compiled_tpr", "a_qm_region_beside_a_compiled_seed",
        "coupled_regime_without_a_cpmd_input", "classical_regime_with_a_cpmd_input",
        "a_term_its_files_state"])
def test_a_seed_states_one_deck_per_engine_and_a_compiled_one_its_own_system(kind, files,
                                                                              extra, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.mandate import Stage

    with nullcontext() if valid else pytest.raises(ValidationError):
        Stage.model_validate({"name": "s", "kind": kind, "seed": {"files": files}, **extra})


@pytest.mark.parametrize("schema", [2, 3])
def test_a_qm_part_named_by_its_preset_is_hashed_as_it_was_approved(schema):
    """The orthogonal QM fields, unset, leave the digest's input as it was."""
    mandate = Mandate.model_validate({
        "question": "q", "schema": schema,
        "system": {"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt", "cutoff_ry": 70}}}})
    assert mandate.body()["system"]["hamiltonian"]["qm"] == {"method": "blyp_mt",
                                                             "cutoff_ry": 70.0}



@pytest.mark.parametrize("lmax", [{"C": "p"}, {"C": "X"}])
def test_an_lmax_cpmd_reads_as_no_channel_is_refused(lmax):
    """CPMD reads the channel letter case-sensitively: a lowercase one is no channel."""
    from pydantic import ValidationError

    from myrmidon.core.mandate import QM

    with pytest.raises(ValidationError):
        QM(method="blyp_mt", pseudopotential_lmax=lmax)
