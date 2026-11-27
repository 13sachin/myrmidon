from types import SimpleNamespace as NS

import pytest

from myrmidon.core.lineage import Lineage, satisfies, written_with

# (a value as a file writes it, the researcher's constraint, met)
CONSTRAINTS = [
    ("300 300", 300, True),
    ("300 310", 300, False),
    ("no", False, True),
    ("yes", False, False),
    ("500. 300. 30.", "500 300 30", True),
    ("0.002", {"max": 0.001}, False),
    ("0.001", [0.001, 0.0005], True),
    ("h-bonds", "H-bonds", True),
]


@pytest.mark.parametrize("value,constraint,met", CONSTRAINTS)
def test_a_decision_reads_the_value_as_the_engine_writes_it(value, constraint, met):
    assert satisfies(value, constraint) is met


def _chain(segments: int) -> list:
    """A chain of restarts, each segment reading both files of the one before."""
    events = [NS(event_id="e0", tool="t", ok=True, kind="call", knowledge_refs=[],
                 inputs=[NS(path="sys", role="structure", sha256="S")],
                 outputs=[NS(path="a0", sha256="a0"), NS(path="b0", sha256="b0")])]
    for n in range(1, segments):
        events.append(NS(event_id=f"e{n}", tool="t", ok=True, kind="call",
                         knowledge_refs=[], inputs=[
                             NS(path=f"a{n-1}", role="restart", sha256=f"a{n-1}"),
                             NS(path=f"b{n-1}", role="geometry", sha256=f"b{n-1}")],
                         outputs=[NS(path=f"a{n}", sha256=f"a{n}"),
                                  NS(path=f"b{n}", sha256=f"b{n}")]))
    return events


def test_the_walk_is_linear_in_a_chain_of_restarts():
    """Without memoizing, the walk doubles per segment."""
    events = _chain(60)
    lin = Lineage(NS(ledger=NS(events=lambda: iter(events))),
                  lambda tool, param: {"structure": "structure"}.get(param, "restart"),
                  identity={"structure", "restart"}, parameters=set())
    verdict = lin.fits("a59", "a59", "restart", {"S"})
    assert (verdict.ok, verdict.reached, len(lin._memo) <= 120) == (True, True, True)


def _rewritten_index(sources):
    edges = [*(('index', source) for source in sources),
             ('trajectory', 'index'), ('snapshot', 'trajectory')]
    events = [NS(event_id=f'e{n}', tool='t', ok=True, kind='call', knowledge_refs=[],
                 inputs=[NS(path=source, role='identity', sha256=source)],
                 outputs=[NS(path=target, sha256=target)])
              for n, (target, source) in enumerate(edges)]
    return Lineage(NS(ledger=NS(events=lambda: iter(events))),
                   lambda tool, role: role, identity={'identity'}, parameters=set())


@pytest.mark.parametrize('sources', [('system', 'snapshot'), ('snapshot', 'system')])
@pytest.mark.parametrize('first', ['index', 'trajectory', 'snapshot'])
def test_a_rewritten_index_keeps_its_grounded_descendants(sources, first):
    lin = _rewritten_index(sources)
    lin.fits(first, first, 'identity', {'system'})
    verdict = lin.fits('snapshot', 'snapshot', 'identity', {'system'})
    assert (verdict.ok, verdict.reached) == (True, True)


@pytest.mark.parametrize('sources', [('snapshot',), ('foreign', 'snapshot')])
def test_a_cycle_without_a_system_producer_cannot_establish_identity(sources):
    lin = _rewritten_index(sources)
    verdict = lin.fits('snapshot', 'snapshot', 'identity', {'system'})
    assert not verdict.ok


def _run(ok: bool, refs: list[str]) -> Lineage:
    def ev(eid, tool, inputs, outputs, ok=True, refs=()):
        return NS(event_id=eid, tool=tool, ok=ok, kind="call", knowledge_refs=list(refs),
                  inputs=[NS(path=p, role=r, sha256=p) for p, r in inputs],
                  outputs=[NS(path=p, sha256=p) for p in outputs])

    events = [ev("e1", "grompp", [("sys.gro", "structure")], ["md.tpr"]),
              ev("e2", "mdrun", [("md.tpr", "tpr")], []),
              ev("e3", "job_status", [], ["md.cpt"], ok=ok, refs=["collects:e2", *refs])]
    kinds = {"structure": "structure", "tpr": "tpr"}
    return Lineage(NS(ledger=NS(events=lambda: iter(events))),
                   lambda tool, param: kinds.get(param), identity={"structure", "checkpoint"},
                   parameters=set())


# (whether the run's collection ended well, what it says, whether its checkpoint descends from
# the system): a run stopped at its walltime still wrote its checkpoint from what was
# submitted; one whose node read other inputs than were submitted wrote it from nothing on
# record
COLLECTIONS = [(True, [], True), (False, [], True), (False, ["RECEIPT_INPUT_CHANGED"], False)]


@pytest.mark.parametrize("ok,refs,reached", COLLECTIONS)
def test_a_runs_checkpoint_is_its_submissions_however_it_ended(ok, refs, reached):
    verdict = _run(ok, refs).fits("md.cpt", "md.cpt", "checkpoint", {"sys.gro"})
    assert (verdict.ok and verdict.reached) is reached


def _built(itp: str) -> Lineage:
    """A deposit's chain and ligand selected, the ligand parametrised, and a system built from
    the chain and that ligand, its molecule file ``itp``: the calls as the ledger records
    them, read with the kinds the tools' contracts declare."""
    import myrmidon.tools as basic
    from myrmidon.core.contracts import IDENTITY, parameter_kinds
    from myrmidon.core.lineage import kind_read

    basic.register_all()

    def ev(eid, tool, inputs, outputs):
        return NS(event_id=eid, tool=tool, ok=True, kind="call", knowledge_refs=[],
                  inputs=[NS(path=p, role=r, sha256=p) for p, r in inputs],
                  outputs=[NS(path=p, sha256=p) for p in outputs])

    events = [
        ev("e1", "structure_select", [("3htb.pdb", "structure")], ["chain.pdb", "jz4.pdb"]),
        ev("e2", "ligand_parametrize", [("jz4.pdb", "structure")],
           ["jz4.gro", "jz4.itp", "posre_jz4.itp"]),
        ev("e3", "system_build", [("chain.pdb", "structure"),
                                  ("jz4.gro", "ligands[0].structure"),
                                  (itp, "ligands[0].itp"),
                                  ("posre_jz4.itp", "ligands[0].restraints")], ["built.gro"])]
    return Lineage(NS(ledger=NS(events=lambda: iter(events))), kind_read, set(IDENTITY),
                   parameter_kinds())


def test_a_system_built_from_a_parametrised_ligand_descends_from_the_deposit():
    verdict = _built("jz4.itp").fits("built.gro", "built.gro", "structure", {"3htb.pdb"})
    assert (verdict.ok, verdict.reached) == (True, True)


def test_a_molecule_file_no_call_made_from_the_deposit_is_outside_the_system():
    """Each file of a listed component is read as its kind: a molecule file brought from
    elsewhere is what the built system does not descend through."""
    verdict = _built("brought.itp").fits("built.gro", "built.gro", "structure", {"3htb.pdb"})
    assert (verdict.ok, verdict.chain[-1]) == (False, ("brought.itp", "itp"))


#: the structure pdb2gmx wrote for the system: what a manifest's atoms are read from
ORIGIN = "0" * 64


def _ref(n: int, role: str = "structure"):
    from myrmidon.core.artifacts import ArtifactRef

    return ArtifactRef(path=f"input/{n}.gro", role=role, sha256=f"{n}" * 64, size_bytes=1)


def _recorded(ws_ctx, tool_name, read, wrote, contract=None, params=None):
    """A call of ``tool_name`` as the ledger records it, its layouts declared by its
    contract."""
    from myrmidon.core.contracts import layout_records
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.tool import REGISTRY

    contract = contract or REGISTRY.get(tool_name).contract
    ws_ctx.workspace.ledger.append(ProvenanceEvent(
        tool=tool_name, inputs=read, outputs=[wrote],
        layouts=layout_records(contract, ws_ctx, params or {}, read, [wrote])))


# (the calls that made a structure from the system's, in turn; how its atoms stand to the
# system's): a chain of calls that each declare they keep their input's atoms keeps them; a
# call that declares nothing (solvate adds water) establishes nothing, whatever the count
CHAINS = [([], "same"), (["gmx_editconf"], "same"), (["gmx_editconf", "gmx_editconf"], "same"),
          (["gmx_editconf", "gmx_solvate"], "unresolved")]


@pytest.mark.parametrize("chain,status", CHAINS)
def test_an_outputs_atoms_are_an_inputs_only_as_its_call_declared(ws_ctx, chain, status):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.lineage import atom_descent

    file = ArtifactRef(path="input/conf.gro", role="structure", sha256=ORIGIN, size_bytes=1)
    for n, name in enumerate(chain, start=1):
        made = _ref(n)
        _recorded(ws_ctx, name, [file], made, params={"structure": file.path})
        file = made
    assert atom_descent(ws_ctx.workspace, file.sha256, ORIGIN) == status


def test_a_file_with_the_same_atoms_no_call_vouches_for_establishes_nothing(ws_ctx):
    from myrmidon.core.lineage import atom_descent

    assert atom_descent(ws_ctx.workspace, _ref(7).sha256, ORIGIN) == "unresolved"


# (whether the call read the mapping it declares, how the output's atoms stand): a declared
# mapping is a mapping to translate, never the same atoms; one whose mapping was not read is
# nothing
@pytest.fixture
def mapped_atoms(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.contracts import AtomMapping, Contract, MappedAtoms, Produces

    origin = ArtifactRef(path="input/conf.gro", role="structure", sha256=ORIGIN, size_bytes=1)
    target = _ref(9)
    path = ws_ctx.workspace.stage("mapping") / "atoms.json"
    path.write_text(AtomMapping(source=origin, source_atoms=1,
        targets=[MappedAtoms(target=target, source_ordinals=[1, None])]).model_dump_json())
    mapping = ArtifactRef.from_path(path, "mapping", root=ws_ctx.workspace.root)
    contract = Contract(consumes={"structure": "structure", "mapping": "data"},
                        produces=(Produces("structure",
                                           layout_of=lambda _p: ("mapped", "mapping")),))
    return origin, target, mapping, contract


@pytest.mark.parametrize("also_read,status", [(1, "mapped"), (0, "unresolved")])
def test_a_declared_mapping_is_one_to_translate(ws_ctx, mapped_atoms, also_read, status):
    from myrmidon.core.lineage import atom_descent

    origin, target, mapping, contract = mapped_atoms
    _recorded(ws_ctx, "t", [origin, *([mapping][:also_read])], target, contract=contract)
    assert atom_descent(ws_ctx.workspace, target.sha256, ORIGIN) == status


def test_a_mapping_does_not_establish_descent_from_an_unrelated_origin(ws_ctx, mapped_atoms):
    from myrmidon.core.lineage import atom_descent

    origin, target, mapping, contract = mapped_atoms
    _recorded(ws_ctx, "t", [origin, mapping], target, contract=contract)
    assert atom_descent(ws_ctx.workspace, target.sha256, "unrelated") == "unresolved"


def test_a_changed_mapping_cannot_establish_atom_descent(ws_ctx, mapped_atoms):
    from myrmidon.core.lineage import atom_descent

    origin, target, mapping, contract = mapped_atoms
    _recorded(ws_ctx, "t", [origin, mapping], target, contract=contract)
    ws_ctx.workspace.resolve(mapping.path).write_text("{}")
    assert atom_descent(ws_ctx.workspace, target.sha256, ORIGIN) == "unresolved"


@pytest.fixture
def parametrised(ws_ctx):
    """A molecule and its restraints, both written by one recorded call."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    run = ws.stage("ligand")
    (run / "mol.itp").write_text("[ moleculetype ]\nMOL 3\n")
    (run / "posre.itp").write_text("[ position_restraints ]\n1 1 1000 1000 1000\n")
    ws.ledger.append(ProvenanceEvent(tool="ligand_parametrize", outputs=[
        ArtifactRef.from_path(run / "mol.itp", "itp", root=ws.root),
        ArtifactRef.from_path(run / "posre.itp", "position_restraints", root=ws.root)]))
    return ws, run


def test_a_file_written_with_another_is_found_by_the_bytes_of_the_first(parametrised):
    ws, run = parametrised
    assert written_with(ws, run / "mol.itp", "position_restraints") == ws.relpath(
        run / "posre.itp")


def test_a_file_edited_since_its_call_has_nothing_written_with_it(parametrised):
    """Bytes no recorded call wrote take nothing another call wrote beside the old ones."""
    ws, run = parametrised
    (run / "mol.itp").write_text("[ moleculetype ]\nMOL 3\n; edited\n")
    assert written_with(ws, run / "mol.itp", "position_restraints") is None


def test_a_booked_preparation_is_found_through_its_collection(ws_ctx):
    """A system molecule built from what a collected charge job wrote: its preparation is
    the submission, its prepared form the collection's result."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import PreparedForm
    from myrmidon.core.lineage import COLLECTS, prepared_forms
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    run, built = ws.stage("ligand"), ws.stage("build")
    (run / "mol.itp").write_text("[ moleculetype ]\nMOL 3\n")
    (built / "MOL.itp").write_text("[ moleculetype ]\nMOL 3\n; its own atom types apart\n")
    made = ArtifactRef.from_path(run / "mol.itp", "itp", root=ws.root)
    submitted = ws.ledger.append(ProvenanceEvent(tool="ligand_parametrize"))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", outputs=[made], knowledge_refs=[f"{COLLECTS}{submitted}"],
        result=PreparedForm(molecule="MOL", hydrogens=8, net_charge=0, mode="present")))
    ws.ledger.append(ProvenanceEvent(tool="system_build", inputs=[made], outputs=[
        ArtifactRef.from_path(built / "MOL.itp", "itp", root=ws.root)]))
    assert [ev.event_id for ev, _ in prepared_forms(ws, [ws.relpath(built / "MOL.itp")])] == [
        submitted]


# --- the choices a study states ----------------------------------------------------------


@pytest.fixture
def stated(ws_ctx, monkeypatch):
    """A study whose ledger states a choice about ``a.txt``: (the workspace, a function
    that states it again for the file's present bytes, the stating event's id)."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.validation import CHOICE_KINDS, Candidate, ChoiceKind, ModelingChoice

    monkeypatch.setitem(CHOICE_KINDS, "shade", ChoiceKind("shade", "paint", str, str))
    ws = ws_ctx.workspace
    (ws.root / "a.txt").write_text("first\n")

    def state() -> str:
        return ws.ledger.append(ProvenanceEvent(
            tool="mix", outputs=[ArtifactRef.from_path(ws.root / "a.txt", "data", root=ws.root)],
            choices_stated=[ModelingChoice(
                id="shade:a", kind="shade", subject="a", about="a.txt",
                candidates=(Candidate(key="red", label="red"),
                            Candidate(key="blue", label="blue")))]))

    return ws, state, state()


def _settle(ws, event: str) -> None:
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.validation import ChoiceSettlement

    ws.ledger.append(ProvenanceEvent(tool="paint", choices_settled=[ChoiceSettlement(
        choice_id="shade:a", event=event, chosen="red", by="researcher", said="red")]))


def test_a_file_whose_bytes_changed_since_its_statement_meets_no_choice(stated):
    from myrmidon.core.lineage import choice_met

    ws, _, _ = stated
    (ws.root / "a.txt").write_text("second\n")
    assert choice_met(ws, "shade", "a.txt") is None


def test_a_settlement_is_met_with_the_statement_it_settled(stated):
    from myrmidon.core.lineage import choice_met

    ws, _, event = stated
    _settle(ws, event)
    assert choice_met(ws, "shade", "a.txt")[1].chosen == "red"


def test_a_file_stated_anew_is_open_whatever_settled_its_earlier_statement(stated):
    from myrmidon.core.lineage import choice_met

    ws, state, event = stated
    _settle(ws, event)
    state()
    assert choice_met(ws, "shade", "a.txt")[1] is None


@pytest.mark.parametrize("native_only,expected", [(True, None), (False, "input.inp")])
def test_generated_system_source_excludes_native_enrollment(ws_ctx, native_only, expected):
    from myrmidon.core.lineage import system_file
    from myrmidon.core.mandate import Mandate

    mandate = Mandate.model_validate({"question": "q", "system": {"files": [{
        "path": "input.inp", "kind": "cpmd_input", "native_only": native_only}]}})
    assert system_file(ws_ctx.workspace, mandate, "cpmd_input") == expected


@pytest.mark.parametrize("change", [False, True])
def test_native_external_roots(native_study, change):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import lineage, stage_files, submission_findings
    from myrmidon.core.mandate import read_mandate

    ws = native_study.workspace
    mandate = read_mandate(ws)
    prepared = {key: path for key, path in stage_files(ws, "native").items()
                if key != "provenance"}
    path = ws.resolve(prepared["cpmd_input"])
    assert lineage(ws).stage_of(prepared["cpmd_input"], sha256_file(path)) == "native"
    if change:
        ws.resolve(prepared["native:extra/data"]).write_bytes(b"different")
    found = submission_findings(ws, mandate, "stage_run", {"stage": "native", "inputs": prepared},
                                {}, "simulated")
    assert ("NATIVE_INPUT_IDENTITY" in {f.id for f in found}) is change
    assert not [f for f in found if f.severity == "block"] if not change else found
