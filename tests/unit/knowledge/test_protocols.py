"""Protocols: published pipelines, and the rule that they are never a rule.

An input set says what a value should be. A protocol says what sequence a published pipeline
runs. A mandate is one study's instance of a sequence, with its system, its decisions, its
ceiling and its approval. Each object does one job: an input set carries no ordered `stages`
list of its own, and a protocol states no values.

The load-bearing test in this file is the one that proves a researcher may ignore a
published pipeline entirely. "Classical equilibration before QM/MM" is one protocol, not a
law, and the harness has no standing to hold it as one.
"""

import pytest
import yaml
from tests.conftest import GROMACS_FIXTURES, compiles, fixture_sets, prepqm_answers

from myrmidon.core.mandate import read_mandate, record_approval
from myrmidon.core.tool import REGISTRY
from myrmidon.knowledge.protocols import ProtocolStore

SHIPPED = ("mimic_qmmm_solvated_solute", "fm_reference_singlepoint")


def test_solute_protocol_keeps_its_published_id_as_an_alias():
    store = ProtocolStore.builtin()
    assert store.get("mimic_qmmm_solvated_solute").id == "qmmm_solvated_solute"


@pytest.mark.parametrize("name", ["qmmm_solvated_solute", "qmmm_ligand_in_protein",
                                 "qmmm_covalent_region"])
def test_qmmm_protocols_have_coupled_stages_without_parameter_fitting(name):
    stages = ProtocolStore.builtin().get(name).stages
    assert any(s.regime == "qmmm" for s in stages)
    assert {s.kind for s in stages} <= {"minimize", "dynamics"}


def test_ligand_in_protein_lookup_returns_a_qmmm_protocol():
    assert ProtocolStore.builtin().search("QM/MM ligand in protein")[0].id == (
        "qmmm_ligand_in_protein")


def _wf(tmp_path, **over):
    body = {
        "id": "toy",
        "title": "a toy pipeline",
        "applicability": "testing",
        "given": ["structure"],
        "stages": [{"name": "a", "kind": "minimize"}],
        "sources": [{"kind": "in_house", "text": "this test", "evidence": ["ev-1"]}],
        **over,
    }
    directory = tmp_path / "protocols"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{body['id']}.yaml").write_text(yaml.safe_dump(body))
    return ProtocolStore(path=directory, builtin_path=tmp_path / "absent")


# --- the shipped store ------------------------------------------------------------


PROTOCOL = "mimic_qmmm_solvated_solute"


@pytest.fixture
def from_protocol(ws_ctx, solvated):
    """A mandate written from the protocol alone, over acetone in water."""
    written = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "acetone under QM/MM", "ceiling_core_h": 5000.0, "protocol": PROTOCOL,
        "system_files": [{"path": solvated["structure"], "kind": "structure"},
                         {"path": solvated["topology"], "kind": "topology"}]})
    assert written.ok, written.summary
    return read_mandate(ws_ctx.workspace)


def test_a_mandate_written_from_a_protocol_holds_its_stages_deliverables_and_hamiltonian(
        from_protocol):
    protocol = ProtocolStore.builtin().get(PROTOCOL)
    held = from_protocol
    assert (held.method.protocol, [s.name for s in held.method.stages],
            [d.name for d in held.deliverables], held.system.hamiltonian.qm.method) == (
        protocol.ref, [s.name for s in protocol.stages], [d.name for d in protocol.deliverables],
        protocol.hamiltonian.qm.method)


def test_an_unknown_protocol_is_refused(ws_ctx):
    unknown = REGISTRY.call("mandate_write", ws_ctx, {"question": "q", "protocol": "no_such"})
    assert unknown.error.code == "PROTOCOL_UNKNOWN"


def test_a_protocols_region_charge_is_the_topologys_proposed_with_its_source(from_protocol):
    """A protocol states no charge: the region's is the topology's, proposed for the
    researcher to lock."""
    held = from_protocol
    assert (held.method.stage("production").qm_region.charge,
            "production.qm_region.charge" in {k for p in held.decisions.proposed
                                               for k in p.locks}) == (0, True)


@pytest.fixture
def recharged(ws_ctx, solvated, from_protocol):
    """The approved mandate's ligand charged anew in its topology: one atom's charge lowered
    by one; grompp preprocessing it as it then reads."""
    record_approval(ws_ctx.workspace, from_protocol, approver="researcher", via="terminal")
    itp = ws_ctx.workspace.resolve(solvated["topology"]).parent / "acetone.itp"
    rows = itp.read_text().splitlines()
    at = next(i for i, ln in enumerate(rows) if ln.strip().startswith("[ atoms ]")) + 1
    while rows[at].strip().startswith(";") or not rows[at].strip():
        at += 1
    cols = rows[at].split()
    cols[6] = f"{float(cols[6]) - 1:.4f}"
    rows[at] = " ".join(cols)
    itp.write_text("\n".join(rows) + "\n")
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_anion.top")
    return ws_ctx


def test_a_revision_reads_a_recharged_ligands_charge_again(recharged):
    """A proposal is no statement: revised, the mandate reads the charge anew."""
    revised = REGISTRY.call("mandate_write", recharged, {
        "question": "acetone under QM/MM", "revise": True, "reason": "the ligand reprotonated"})
    assert (revised.ok, read_mandate(recharged.workspace).method.stage("production")
            .qm_region.charge) == (True, -1)


def test_a_charge_the_researcher_locks_stands_against_the_topologys(recharged):
    oxidised = {"said": "the radical cation", "locks": {"production.qm_region.charge": 0}}
    locked = REGISTRY.call("mandate_write", recharged, {
        "question": "acetone under QM/MM", "revise": True, "reason": "the oxidised state",
        "decisions_yours": [oxidised]})
    assert (locked.ok, read_mandate(recharged.workspace).method.stage("production")
            .qm_region.charge) == (True, 0)

# --- what the schema refuses -------------------------------------------------------


def test_a_protocol_without_a_source_is_refused(tmp_path):
    """The input set store's rule, for the same reason: a sequence nobody published and
    nobody can follow back is one person's habit, not knowledge."""
    directory = tmp_path / "protocols"
    directory.mkdir(parents=True)
    (directory / "bare.yaml").write_text(yaml.safe_dump({
        "id": "bare", "title": "t", "applicability": "a",
        "stages": [{"name": "a", "kind": "minimize"}],
    }))
    with pytest.raises(ValueError):
        ProtocolStore(path=directory, builtin_path=tmp_path / "absent").get("bare")


# --- a study's relation to a protocol -----------------------------------------------


# (what a protocol states beside its stage `a`, whether it holds together): free to depart,
# not free to be broken
SEQUENCES = [
    ({"stages": [{"name": "a", "kind": "minimize"},
                 {"name": "b", "kind": "dynamics", "ensemble": "NVE", "steps": 10,
                  "starts_from": "a"}]}, True),
    ({"stages": [{"name": "a", "kind": "minimize", "starts_from": "b"},
                 {"name": "b", "kind": "dynamics", "ensemble": "NVE", "steps": 10}]}, False),
    ({"invariants": [{"id": "X", "equal": ["$a.dt", "$c.dt"], "message": "m"}]}, False),
    ({"deliverables": [{"name": "d", "property": "rmsd", "over": "c"}]}, False),
]


@pytest.mark.parametrize("over,holds", SEQUENCES)
def test_an_adapted_sequence_still_has_to_hold_together(tmp_path, over, holds):
    """A stage starts from an earlier one; a rule and a deliverable name its stages."""
    store = _wf(tmp_path, **over)
    if holds:
        assert store.get("toy").stages
    else:
        with pytest.raises(ValueError):
            store.get("toy")


def test_the_shipped_pack_says_which_systems_each_recipe_is_for():
    """A recipe distilled from one tutorial system must not be sent every system under
    that system's name. Each recipe states the class of system it holds for; a value that
    is one system's fact is derived, not shipped; an id a study cited under an alias still
    resolves, and its version says whether the values changed."""
    from myrmidon.knowledge.inputsets import resolve

    sets, protocols = fixture_sets(), ProtocolStore.builtin()
    unclassed = [i.id for i in [*sets.all(), *protocols.all()] if not i.system_class]
    assert not unclassed
    for item, store in [(i, sets) for i in sets.all()] + [(p, protocols)
                                                           for p in protocols.all()]:
        for old in item.aliases:
            assert store.get(old).id == item.id
    box = resolve(sets.get("box_qmmm_solute"))
    assert "distance_nm" in box.missing and "distance_nm" not in box.values


def test_a_protocol_is_priced_on_the_machine_that_looks_it_up(ctx):
    """A protocol holds no core-hour: its stages are priced on this machine's billing, so a
    node billed at twice the rate prices them at twice the core-hours, in a lookup as in a
    preview."""
    from myrmidon.config import PartitionCompute

    def priced(billed: float):
        ctx.config.compute.partitions = {"p": PartitionCompute(
            cores_per_node=128, billed_per_node_h=billed, node_exclusive=True)}
        ctx.config.compute.default_partition = "p"
        found = REGISTRY.call("protocol_lookup", ctx, {"query": "mimic_qmmm_solvated_solute"})
        preview = REGISTRY.call("protocol_preview", ctx,
                                {"protocol": "mimic_qmmm_solvated_solute"})
        assert preview.ok, preview.summary
        assert found.protocols[0].total_core_h == preview.estimate_core_h > 0
        # the classical stages' step is a force field's, which no system names here
        assert [u.split()[0] for u in found.protocols[0].unpriced] == ["equilibrate"]
        return preview.estimate_core_h

    assert priced(256.0) == pytest.approx(2 * priced(128.0), rel=1e-3)
    assert not REGISTRY.call("protocol_preview", ctx, {"protocol": "no_such"}).ok


def test_a_protocols_stages_are_built_on_the_system_and_priced_for_its_length(
        ws_ctx, solvated):
    """Given the built system, each prepared stage is rendered and built by the engine's
    preprocessor in a throwaway study — the study's ledger records none of it — and a run
    is priced for the length the study sets."""
    prepqm_answers(ws_ctx.process, "ids")  # the region each coupled stage partitions
    before = len(list(ws_ctx.workspace.ledger.events()))
    obs = REGISTRY.call("protocol_preview", ws_ctx, {
        "protocol": "mimic_qmmm_solvated_solute", **solvated,
        "overrides": {"equilibrate": {"nsteps": 25000}}})
    assert obs.ok, obs.text
    assert "minimise" in obs.text and "renders and builds" in obs.text
    assert "does NOT" not in obs.text
    heat = REGISTRY.call("protocol_preview", ws_ctx, {
        "protocol": "mimic_qmmm_solvated_solute", **solvated})
    assert obs.estimate_core_h < heat.estimate_core_h  # a shorter heating run costs less
    assert len(list(ws_ctx.workspace.ledger.events())) - before == 2  # the two previews
    assert not list((ws_ctx.workspace.state_dir / "preview").iterdir())


def test_a_stage_basis_naming_no_stage_fails_to_load(tmp_path):
    with pytest.raises(ValueError, match="stage"):
        _wf(tmp_path, stage_basis={"absent": {"rationale": "test"}}).get("toy")


def test_a_stage_basis_preserves_its_source_and_validation(tmp_path):
    protocol = _wf(tmp_path, stage_basis={"a": {
        "rationale": "relax the starting coordinates", "source": 0,
        "validated_on": "small solvated solutes"}}).get("toy")
    basis = protocol.stage_basis["a"]
    assert basis.model_dump() == {"rationale": "relax the starting coordinates", "source": 0,
                                  "validated_on": "small solvated solutes"}


def test_a_stage_basis_source_must_resolve_in_the_protocol(tmp_path):
    with pytest.raises(ValueError, match="source"):
        _wf(tmp_path, stage_basis={"a": {"rationale": "test", "source": 1}}).get("toy")


def test_every_protocol_deliverable_names_a_property_that_is_offered():
    from myrmidon.observables.registry import offered

    named = {d.property for p in ProtocolStore.builtin().all() for d in p.deliverables
             if d.property}
    assert named - set(offered()) == set()
