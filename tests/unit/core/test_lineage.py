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
@pytest.mark.parametrize("ordinal,rows", [(1, [2]), (2, [3]), (3, [1]), (4, [6]),
                                          (5, [7]), (6, None), (7, []), (8, [])])
def test_template_copies_distinguish_exceptions_gaps_and_additions(ordinal, rows):
    from myrmidon.core.contracts import AtomMapping, AtomRange, MappedAtoms

    target = MappedAtoms(target=_ref(2), ranges=[
        AtomRange(source_start=2, target_start=1, count=2, source_stride=4,
                  target_stride=3, offsets=(0, 1)),
        AtomRange(source_start=None, target_start=7, count=1, target_stride=2, offsets=(0, 1)),
    ], exceptions=[(3, 1)])
    mapping = AtomMapping(source=_ref(1), source_atoms=7, targets=[target])
    assert mapping.targets[0].sources(ordinal) == rows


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


def test_a_sealed_mapping_cannot_establish_atom_descent(ws_ctx, mapped_atoms):
    from myrmidon.core.lineage import atom_descent

    origin, target, mapping, contract = mapped_atoms
    _recorded(ws_ctx, "t", [origin, mapping], target, contract=contract)
    ws_ctx.workspace.restrict_access((mapping.path,), blinded=False)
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
        result=PreparedForm(molecule="MOL", hydrogens=8, net_charge=0, mode="bonded file")))
    ws.ledger.append(ProvenanceEvent(tool="system_build", inputs=[made], outputs=[
        ArtifactRef.from_path(built / "MOL.itp", "itp", root=ws.root)]))
    assert [ev.event_id for ev, _ in prepared_forms(ws, [ws.relpath(built / "MOL.itp")])] == [
        submitted]


@pytest.mark.parametrize("change", [False, True])
def test_a_compiled_seeds_files_are_held_at_the_gate(supplied_study, change):
    from myrmidon.core.artifacts import consumed_inputs, sha256_file
    from myrmidon.core.lineage import lineage, stage_files, submission_findings
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.simulation import read_protocol

    ws = supplied_study.workspace
    mandate = read_mandate(ws)
    prepared = {key: path for key, path in stage_files(ws, "supplied").items()
                if key != "provenance"}
    path = ws.resolve(prepared["cpmd_input"])
    assert lineage(ws).stage_of(prepared["cpmd_input"], sha256_file(path)) == "supplied"
    if change:  # a companion edited after its preparation
        ws.resolve(prepared["companion:extra/data"]).chmod(0o644)
        ws.resolve(prepared["companion:extra/data"]).write_bytes(b"different")
    params = {"stage": "supplied", "inputs": prepared}
    found = submission_findings(ws, read_protocol(ws), mandate, "stage_run",
                                params, {}, "simulated", inputs=consumed_inputs(params, ws.root),
                                compiled_stages=frozenset({"supplied"}))
    assert ("SEED_INPUT_IDENTITY" in {f.id for f in found}) is change
    assert not [f for f in found if f.severity == "block"] if not change else found


@pytest.mark.parametrize(("target", "backend", "ntasks", "blocked"), [
    ("slurm", "slurm", 8, True),
    ("slurm", "psij-slurm", 8, True),
    ("slurm", "psij-slurm", 4, False),
    ("local", "psij-local", 8, True),
    ("local", "psij-slurm", 8, False),
    ("psij-slurm", "psij-slurm", 8, True),
    ("psij-slurm", "slurm", 8, False),
    ("psij-local", "local", 8, False),
    ("simulated", "simulated", 8, True),
    ("test@adapter", "test@adapter", 8, True),
    ("slurm@v1", "psij-slurm", 8, True),  # accepted by earlier mandate validation
])
def test_booking_locks_follow_the_backend_family_or_exact_adapter(
        ws_ctx, target, backend, ntasks, blocked):
    from myrmidon.core.lineage import submission_findings
    from myrmidon.core.mandate import LockRule, Mandate

    mandate = Mandate(question="Run the calculation", locks=[
        LockRule(said="Use up to four tasks", target=target, keys={"ntasks": {"max": 4}}),
    ])
    findings = submission_findings(ws_ctx.workspace, None, mandate, "script_run",
                                  {}, {"ntasks": ntasks}, backend, inputs=[],
                                  compiled_stages=frozenset())
    assert [(f.id, f.severity) for f in findings] == (
        [("MANDATE_DECISION", "block")] if blocked else [])


# --- a stage's files and runs on a study's ledger ---------------------------------------

def test_a_run_belongs_to_the_stage_it_was_submitted_for(ws_ctx):
    """Two stages may compile to the same bytes: a run of one is still no run of the other."""
    from tests.conftest import coupled_study, prepare_and_run, wait_for

    from myrmidon.core.lineage import lineage, stage_files, stage_runs, stages_run
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    md = {"kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 100}
    gro = {"structure": "01_input/acetone_equilibrated.gro"}
    coupled_study(ws_ctx, [{**md, "name": "one"}, {**md, "name": "two", "starts_from": ""}])
    _, one = prepare_and_run(ws_ctx, "one", gro)
    assert wait_for(ws_ctx, one.job_id).ok
    assert prepare_stage(ws_ctx, StagePrepareRequest(stage="two", **gro)).ok
    ws = ws_ctx.workspace
    written = next(a for a in stage_runs(ws, "one")[0][0] if a.role == "trajectory")
    assert (ws.resolve(stage_files(ws, "one")["tpr"]).read_bytes()
            == ws.resolve(stage_files(ws, "two")["tpr"]).read_bytes(),
            bool(stage_runs(ws, "two")), stages_run(ws),
            lineage(ws).stages_behind(written.sha256)) == (True, False, {"one"}, {"one"})


def test_a_mandates_own_input_is_not_replaced_by_a_selection(ws_ctx):
    """A file the researcher named stands, whatever a selection wrote."""
    from tests.conftest import coupled_study

    from myrmidon.core.lineage import system_file
    from myrmidon.core.simulation import SystemFile, read_protocol

    coupled_study(ws_ctx, [{"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT",
                            "temperature_k": 300, "steps": 100}])
    ws = ws_ctx.workspace
    mine = ws.stage("mine") / "mine.ndx"
    mine.write_text("[ System ]\n1\n")
    named = read_protocol(ws)
    named.system.files = [f for f in named.system.files if f.kind != "index"] + [
        SystemFile(path=ws.relpath(mine), kind="index")]
    assert system_file(ws, named, "index") == ws.relpath(mine)


def test_each_stage_reads_the_region_selected_for_it(ws_ctx):
    """Two selections a mandate holds, each read by the stage it was made for."""
    from tests.conftest import _qmmm, _select_on, _study_before_selecting, write_study

    from myrmidon.core.lineage import system_file
    from myrmidon.core.simulation import SimulationSpec, read_protocol
    from myrmidon.engines.mimic.partition_prepare import region_settings

    call, _ = _study_before_selecting(ws_ctx, [_qmmm("one"), _qmmm("two", starts_from="")])
    ws = ws_ctx.workspace
    planned = SimulationSpec.model_validate({"hamiltonian": call["hamiltonian"],
                                             "stages": call["stages"]})
    table = ws.root / "current_pp_info.dat"
    table.write_text(region_settings(ws_ctx, planned, planned.stages[0]).pp_table)
    gro, pp_info = "01_input/acetone_equilibrated.gro", ws.relpath(table)
    picks = {name: {a.role: a.path for a in obs.artifacts} for name, obs in (
        ("one", _select_on(ws_ctx, gro, stage="one", selections=[],
                           components=["ligand", "ACT"], pp_info=pp_info)),
        ("two", _select_on(ws_ctx, gro, stage="two", pp_info=pp_info,
                           selections=["add resname is ACT", "add resid is 2"])))}
    call["system_files"] += [{"path": picks[n]["qm_selection"], "kind": "qm_selection"}
                             for n in picks]
    assert write_study(ws_ctx, call).ok
    spec = read_protocol(ws)
    assert {(name, kind): system_file(ws, spec, kind, name) for name in picks
            for kind in ("cpmd_input", "qm_selection")} == {
        (name, kind): picks[name][kind] for name in picks
        for kind in ("cpmd_input", "qm_selection")}


# (the topology asked of: the revision's own or the bundle a candidate was frozen in; the
# file edited since) -> the record it stands on, newest first
@pytest.mark.parametrize("topology,edited,chain", [
    ("fit/fit_001.r1.top", "", ["fit_001.r1", "fit_001.r0", "d"]),
    ("fit/fit_001.r1.top", "fit/fit_001.r1.top", []),
    ("bundle/cand.top", "", ["fit_001.r1", "fit_001.r0", "d"]),
    ("bundle/cand.top", "bundle/cand.top", []),
])
def test_a_topology_stands_on_the_revision_chain_its_bytes_descend_from(ws_ctx, topology,
                                                                        edited, chain):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.fitting import DatasetSummary, FitSummary, FrozenEvaluationSummary
    from myrmidon.core.lineage import fit_chain
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace

    def written(name: str, role: str = "topology") -> ArtifactRef:
        (ws.root / name).parent.mkdir(exist_ok=True)
        (ws.root / name).write_text(f"; {name}\n")
        return ArtifactRef.from_path(ws.root / name, role, root=ws.root)

    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=DatasetSummary(
        name="d", reference="r.h5", trajectory="r.trr", topology="parent.top", coords="c",
        selection="s", index="i", parameters="m", frames=3, training_frames=[0, 1],
        held_out_frames=[2])))
    first = written("fit/fit_001.r0.top")
    ws.ledger.append(ProvenanceEvent(tool="force_matching_fit", outputs=[first], result=FitSummary(
        fit="fit_001.r0", dataset="d", stage="charges", topology="fit/fit_001.r0.top")))
    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_fit", inputs=[first],
        outputs=[written("fit/fit_001.r1.top"), written("fit/fit_001.r1.itp", "itp")],
        result=FitSummary(fit="fit_001.r1", dataset="d", stage="bonded",
                          parent_fit="fit_001.r0", topology="fit/fit_001.r1.top")))
    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_evaluate", outputs=[written("bundle/cand.top")],
        result=FrozenEvaluationSummary(
            dataset="d", final_sha256=[], selected_fit="fit_001.r1", parent_topology_sha256="p",
            topology="bundle/cand.top", bundle="bundle", bundle_files={},
            bundle_manifest_sha256="m", final_frames=0)))
    if edited:
        (ws.root / edited).write_text("; edited by hand\n")

    assert [getattr(r, "fit", getattr(r, "name", "")) for r in fit_chain(ws, topology)] == chain
