"""The registry's gate on a booking tool: whose finding a call may accept, and a check that
raises."""

import json
from typing import ClassVar

import pytest
from pydantic import BaseModel
from tests.unit.findings_catalog import in_group

from myrmidon.core.evidence import Basis
from myrmidon.core.observation import Observation
from myrmidon.core.tool import REGISTRY, ToolRegistry, ToolSpec, precheck, tool
from myrmidon.core.validation import Finding, Precondition, Theirs
from myrmidon.execution.backend import Resources


class Booking(BaseModel):
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("ntasks",)
    ntasks: int = 1
    preview: bool = False

    def resources(self) -> Resources:
        return Resources(ntasks=self.ntasks)


def _registry(gate, check=lambda ctx, params: []) -> ToolRegistry:
    """A registry of one booking tool, ``spend``, behind ``gate``, checking ``check``."""
    reg = ToolRegistry()
    reg.submission_gate = gate

    @tool("spend", description="x", registry=reg, expensive=True)
    def spend(ctx, params: Booking) -> Observation:
        precheck(ctx, check(ctx, params))
        return Observation(ok=True, summary="submitted")

    return reg


def _budget(ctx, params, name):
    """A budget that is the researcher's to accept."""
    return [Theirs(id="SPEND_THEIRS", message="48 core-h")], ["budget"]


def test_a_persons_call_accepts_a_finding_that_is_theirs(ws_ctx):
    ws_ctx.person = "researcher"
    obs = _registry(_budget).call("spend", ws_ctx, {})
    assert (obs.ok, list(ws_ctx.workspace.ledger.events())[-1].warnings_acknowledged) == (
        True, ["SPEND_THEIRS"])


def test_a_models_call_is_refused_on_a_finding_that_is_the_researchers(ws_ctx):
    ws_ctx.person = None
    obs = _registry(_budget).call("spend", ws_ctx, {})
    assert (obs.ok, obs.error.code) == (False, "SPEND_THEIRS")


def _raises(ctx, params):
    raise OSError("stat failed")


def test_a_booking_tools_check_that_raises_is_a_refusal_never_a_crash(ws_ctx):
    obs = _registry(lambda ctx, params, name: ([], []), _raises).call("spend", ws_ctx, {})
    assert (obs.ok, obs.error.code) == (False, "GATE_RAISED")


def test_a_check_that_raised_is_recorded_as_the_gate_refusing(ws_ctx):
    _registry(lambda ctx, params, name: ([], []), _raises).call("spend", ws_ctx, {})
    assert list(ws_ctx.workspace.ledger.events())[-1].kind == "gate_refused"


# --- a call on what a simulated run wrote ----------------------------------------------


class _Copy(BaseModel):
    source: str
    target: str


def _copier() -> ToolRegistry:
    """A tool that copies a file: it reads one and writes one."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.contracts import Contract

    registry = ToolRegistry()

    @tool("copy_file", description="c", registry=registry,
          contract=Contract(consumes={"source": "data"}))
    def copy_file(ctx, params: _Copy) -> Observation:
        root = ctx.workspace.root
        (root / params.target).write_text((root / params.source).read_text())
        return Observation(ok=True, summary="copied", artifacts=[
            ArtifactRef.from_path(root / params.target, "data", root=root)])
    return registry


def _planted(ws_ctx, synthetic: bool) -> str:
    import json

    stage = ws_ctx.workspace.stage("run")
    (stage / "series.dat").write_text("1 2 3\n")
    if synthetic:  # as a simulated run marks what it wrote
        (stage / "series.dat.myrmidon.json").write_text(json.dumps({"synthetic": True}))
    return "01_run/series.dat"


# (whether the file read was written by a simulated run, the call is synthetic)
@pytest.mark.parametrize("synthetic", [True, False])
def test_a_call_reading_what_a_simulated_run_wrote_is_synthetic(ws_ctx, synthetic):
    obs = _copier().call("copy_file", ws_ctx, {"source": _planted(ws_ctx, synthetic),
                                               "target": "01_run/copy.dat"})
    assert ws_ctx.workspace.ledger.get(obs.provenance_id).synthetic is synthetic


def test_a_call_reading_what_a_synthetic_call_wrote_is_synthetic(ws_ctx):
    registry = _copier()
    registry.call("copy_file", ws_ctx, {"source": _planted(ws_ctx, True),
                                        "target": "01_run/copy.dat"})
    again = registry.call("copy_file", ws_ctx, {"source": "01_run/copy.dat",
                                                "target": "01_run/again.dat"})
    assert ws_ctx.workspace.ledger.get(again.provenance_id).synthetic is True


class _Look(BaseModel):
    path: str


def test_an_observe_event_keeps_only_the_inputs_its_observation_names(ws_ctx):
    registry = ToolRegistry()

    @tool("look", description="l", registry=registry)
    def look(ctx, params: _Look) -> Observation:
        return Observation(ok=True, summary="looked", kind="observe")

    obs = registry.call("look", ws_ctx, {"path": _planted(ws_ctx, False)})
    assert ws_ctx.workspace.ledger.get(obs.provenance_id).inputs == []


#: the most characters a tool's result adds to a conversation, on the study the walk
#: below makes: a result that outgrows its row is a slower session, said here first
RESULT_CEILINGS = {"file_write": 600, "journal_write": 450, "mandate_show": 2800,
                   "stage_prepare": 3200, "stage_run": 2200, "job_status": 2100,
                   "stage_inspect": 2000, "file_read": 900, "study_open": 3200,
                   "observable_measure": 1800}


def test_each_tools_result_on_the_repositorys_fixtures_stays_within_its_size(ws_ctx,
                                                                             nvt_system):
    from tests.conftest import wait_for

    from myrmidon.core.observation import delivered_text, model_view

    sizes = {}

    def call(name, params):
        obs = REGISTRY.call(name, ws_ctx, params)
        sizes[name] = len(delivered_text(model_view(obs)))
        return obs

    call("file_write", {"path": "workspace/notes.txt", "content": "n"})
    call("journal_write", {"kind": "decision", "text": "keep the thermostat"})
    call("mandate_show", {})
    call("stage_prepare", {"stage": "nvt", "structure": nvt_system["structure"]})
    job = call("stage_run", {"stage": "nvt"}).job_id
    wait_for(ws_ctx, job)
    call("job_status", {"job_id": job})
    call("stage_inspect", {"stage": "nvt"})
    call("file_read", {"path": ""})
    call("study_open", {})
    call("observable_measure", {"stage": "nvt", "property": "temperature"})
    assert {name: n for name, n in sizes.items() if n > RESULT_CEILINGS[name]} == {}


def _load_all_tools():
    import myrmidon.tools as basic

    basic.register_all()


def test_registry_invariants():
    """Every registered tool: Observation return type, JSON-serializable schema."""
    _load_all_tools()
    specs = REGISTRY.specs()
    assert len(specs) >= 15
    for spec in specs:
        schema = spec.params_model.model_json_schema()
        json.dumps(schema)  # must round-trip
        assert spec.description, spec.name


class _DummyParams(BaseModel):
    value: int = 1


def _make_registry_with_gated_tool(warn_severity="warn"):
    reg = ToolRegistry()

    def gate(ctx, params):
        return (
            [{"block": Precondition, "warn": Theirs, "info": Finding}[warn_severity](
                id="TEST_WARNING", message="test")],
            ["test_check"],
        )

    def fn(ctx, params):
        precheck(ctx, gate(ctx, params)[0])
        return Observation(ok=True, summary=f"ran with {params.value}")

    reg.register(
        ToolSpec(
            name="dummy_gated",
            description="test tool",
            params_model=_DummyParams,
            expensive=True,
            needs_workspace=False,
        ),
        fn,
    )
    return reg


# (finding severity, the call runs, where the finding is). A block refuses; a warn is the
# researcher's and refuses a caller who is not one; an info is recorded and the call runs.
GATE = [
    ("warn", False, "unapproved"),
    ("info", True, "advisory"),
    ("block", False, "blocking"),
]


@pytest.mark.parametrize("severity,runs,held_in", GATE)
def test_a_block_and_a_researchers_finding_refuse_and_an_info_runs(ctx, severity, runs,
                                                                    held_in):
    reg = _make_registry_with_gated_tool(severity)
    ctx.person = None
    obs = reg.call("dummy_gated", ctx, {"value": 2})
    assert obs.ok is runs
    if not runs:
        assert obs.failure == "gate_refused"
    assert [w.id for w in in_group(obs, held_in)] == ["TEST_WARNING"]


class _BooksUnnamed(BaseModel):
    """Books resources without naming the fields a plan would price it from."""
    walltime_min: int = 60

    def resources(self):
        return None


class _BooksUnchecked(BaseModel):
    """Books resources and names them, but its function does not check before it acts."""
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("value",)
    value: int = 1
    preview: bool = False

    def resources(self):
        return None


# A tool the registry refuses to hold: (params, expensive?, what the refusal names)
UNREGISTRABLE = [
    # the gate would price it as free
    (_BooksUnnamed, True, "RESOURCE_FIELDS"),
    # its own checks could not be collected before it books
    (_BooksUnchecked, True, "precheck"),
]


@pytest.mark.parametrize("params,expensive,names", UNREGISTRABLE)
def test_a_tool_that_breaks_a_registry_rule_is_not_registered(params, expensive, names):
    with pytest.raises(Exception, match=names):
        ToolRegistry().register(
            ToolSpec(name="bad", description="x", params_model=params, expensive=expensive),
            lambda ctx, p: Observation(ok=True, summary="x"),
        )


def test_a_tool_described_at_length_is_not_registered():
    with pytest.raises(Exception, match="at most 300"):
        ToolRegistry().register(
            ToolSpec(name="wordy", description="x" * 301, params_model=_DummyParams),
            lambda ctx, p: Observation(ok=True, summary="x"))


def test_invalid_params_return_failed_observation(ctx):
    _load_all_tools()
    obs = REGISTRY.call("fetch_pdb", ctx, {"wrong_field": 1})
    assert not obs.ok and obs.failure == "invalid_params"


def test_provenance_recorded_per_call(ws_ctx):
    events_before = len(list(ws_ctx.workspace.ledger.events()))
    obs = REGISTRY.call("study_open", ws_ctx, {})
    assert obs.ok
    events = list(ws_ctx.workspace.ledger.events())
    assert len(events) == events_before + 1
    assert obs.provenance_id == events[-1].event_id
    assert events[-1].tool == "study_open"


def test_a_ledger_event_names_the_findings_its_call_surfaced(ws_ctx):
    """Knowledge lives in gates, parsers and diagnostics; the event says which of it was
    in play, by id. A tool's own guard names no finding, so its event names none."""
    obs = REGISTRY.call("inputset_apply", ws_ctx, {
        "inputset": "gromacs.rerun", "method": "forcefield.amber", "output": "01_input/rerun.mdp",
        "overrides": {"integrator": "sd"},
    })
    ids = [f.id for f in obs.findings]
    assert obs.ok and ids and len(ids) == len(set(ids))  # once each
    event = list(ws_ctx.workspace.ledger.events())[-1]
    assert event.kind == "call"
    assert "INPUTSET_VALUE_OVERRIDDEN" in event.knowledge_refs

    guard = REGISTRY.call("file_write", ws_ctx, {"path": "../escape.mdp", "content": "x\n"})
    assert not guard.ok
    assert list(ws_ctx.workspace.ledger.events())[-1].knowledge_refs == []


def test_unexpected_exception_returns_structured_failure(ctx):
    """A tool bug must not crash the server — it becomes an ok=False Observation."""
    reg = ToolRegistry()

    class P(BaseModel):
        pass

    def exploding(ctx, params):
        raise ValueError("dependency blew up")

    reg.register(
        ToolSpec(
            name="exploding",
            description="x",
            params_model=P,
            needs_workspace=False,
        ),
        exploding,
    )
    obs = reg.call("exploding", ctx, {})
    assert not obs.ok and obs.failure == "raised"
    assert "dependency blew up" in obs.log_tail  # the traceback, for diagnosis


def test_a_findings_kind_is_its_class_and_survives_a_record():
    """`severity` is not a field one can pass (a block cannot be built as information by
    mistake), and a finding read back from JSON keeps the kind it was written as."""
    import pytest

    from myrmidon.core.observation import Observation

    with pytest.raises(ValueError):
        Finding(id="X", message="m", severity="block")
    obs = Observation(ok=False, summary="s", findings=[
        Precondition(id="A", message="a"), Theirs(id="B", message="b"),
        Finding(id="C", message="c")])
    back = Observation.model_validate_json(obs.model_dump_json())
    assert [f.severity for f in back.findings] == ["block", "warn", "info"]


def test_two_calls_making_one_stage_at_once_share_it(tmp_path, monkeypatch):
    """A stage another call made between this one's look and its mkdir is this one's too;
    a file in the way is an error, never a loop."""
    from myrmidon.core.workspace import Workspace

    ws = Workspace.create(tmp_path / "study", name="s")
    monkeypatch.setattr(ws, "stages", lambda: [])  # the look saw no stage yet
    (ws.root / "01_analysis").mkdir()  # what the call beside it made meanwhile
    assert ws.stage("analysis") == ws.root / "01_analysis"
    (ws.root / "01_b").write_text("not a directory")
    with pytest.raises(FileExistsError):
        ws.stage("b")


# (a parameter as a client's model spelled it, what the tool receives). A spelling whose
# meaning is not in doubt is read as meant; anything else is left for validation to refuse.
SPELLINGS = [
    ({"concentration_mol_l": "None"}, {"concentration_mol_l": None}),
    ({"concentration_mol_l": "null"}, {"concentration_mol_l": None}),
    ({"concentration_mol_l": 0.15}, {"concentration_mol_l": 0.15}),
    ({"questions": "How long?"}, {"questions": ["How long?"]}),
    ({"questions": '["a?", "b?"]'}, {"questions": ["a?", "b?"]}),
    ({"question": "None"}, {"question": "None"}),  # a string field keeps its words
    ({"concentration_mol_l": ""}, {"concentration_mol_l": None}),  # left empty: no value
    ({"question": ""}, {"question": ""}),
]


@pytest.mark.parametrize("given,read", SPELLINGS)
def test_a_parameter_spelled_as_a_string_is_read_as_meant(given, read):
    from pydantic import BaseModel

    from myrmidon.core.tool import lenient

    class Params(BaseModel):
        question: str = ""
        questions: list[str] = []
        concentration_mol_l: float | None = 0.15

    assert lenient(Params, given) == read


@pytest.mark.parametrize("tool,args", [
    ("mandate_write", {"question": "q", "questions": '["How long, in ps?"]'}),
    ("mandate_write", {"question": "q", "questions": "How long would you like it?"}),
    ("stage_run", {"stage": "x", "walltime_min": "None"}),
    # nested lists written as one word or as nothing, a proposal with what it would lock
    ("mandate_write", {"question": "q", "stages": [
        {"name": "nvt", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 10, "restraints": "protein ligand"}],
        "decisions_proposed": [{"what": "x", "locks": {"npt.duration_ps": 200}}]}),
    # a revision states only what changes; make_ndx's own end written out
    ("mandate_write", {"revise": True, "reason": "a bigger ceiling", "ceiling_core_h": 96}),
    ("gmx_make_ndx", {"structure": "x.gro", "commands": ["q"]}),
])
def test_the_published_schema_admits_the_spellings_the_registry_reads(tool, args):
    """A client checks a call against the schema before the server sees it: the string
    spellings pass it, and the field's own constraints stay on its own type."""
    from mcp.server.mcpserver.utilities.func_metadata import func_metadata

    import myrmidon.tools
    from myrmidon.core.tool import REGISTRY
    from myrmidon.server.mcp_server import _make_handler

    myrmidon.tools.register_all()
    model = func_metadata(_make_handler(REGISTRY.get(tool), None, None, None)).arg_model
    model.model_validate(args)
    if tool == "mandate_write":
        array = model.model_json_schema()["properties"]["questions"]["anyOf"][0]
        assert array["maxItems"] == 3


class _Staged(BaseModel):
    simulated: str
    real: str
    target: str


def test_a_real_file_a_synthetic_call_copied_stays_real(ws_ctx):
    """A call on a simulated run's file that also stages a real one: what reads the staged
    copy reads real bytes."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.contracts import Contract

    registry = _copier()

    @tool("stage_beside", description="s", registry=registry,
          contract=Contract(consumes={"simulated": "data", "real": "data"}))
    def stage_beside(ctx, params: _Staged) -> Observation:
        root = ctx.workspace.root
        (root / params.target).write_text((root / params.real).read_text())
        return Observation(ok=True, summary="staged", artifacts=[
            ArtifactRef.from_path(root / params.target, "data", root=root)])

    simulated = _planted(ws_ctx, True)
    real = ws_ctx.workspace.stage("input") / "real.dat"
    real.write_text("measured\n")
    staged = registry.call("stage_beside", ws_ctx, {
        "simulated": simulated, "real": ws_ctx.workspace.relpath(real),
        "target": "01_run/staged.dat"})
    read = registry.call("copy_file", ws_ctx, {"source": "01_run/staged.dat",
                                               "target": "01_run/again.dat"})
    ledger = ws_ctx.workspace.ledger
    assert (ledger.get(staged.provenance_id).synthetic, read.ok,
            ledger.get(read.provenance_id).synthetic) == (True, True, False)


def test_a_failure_that_states_no_code_is_reported_as_uncoded(ctx):
    """A tool that returns ok=False with no error is the harness's fault, said by a code."""
    reg = ToolRegistry()

    class P(BaseModel):
        pass

    reg.register(ToolSpec(name="uncoded", description="x", params_model=P,
                          needs_workspace=False),
                 lambda ctx, params: Observation(ok=False, summary="nothing found"))
    assert reg.call("uncoded", ctx, {}).error.code == "FAILURE_UNCODED"


def test_output_contract_preserves_unread_input_properties(ws_ctx):
    from myrmidon.core.contracts import Contract, Produces

    registry = ToolRegistry()

    @tool("inspect_outputs", description="inspect", registry=registry,
          contract=Contract(consumes={"source": "mdp"},
                            produces=(Produces("energy", when="source.energies"),)))
    def inspect_outputs(ctx, params: _Copy) -> Observation:
        return Observation(ok=True, summary="inspected")

    source = ws_ctx.workspace.stage("input") / "run.mdp"
    source.write_text("nstenergy = bad\n")
    obs = registry.call("inspect_outputs", ws_ctx,
                        {"source": "01_input/run.mdp", "target": "unused"})
    assert obs.ok
    assert [f.id for f in obs.findings] == ["READER_DATA_UNREAD"]
    assert obs.model_dump()["findings"][0]["details"]["file"] == str(source)
    assert obs.findings[0].details["first_row"] == "bad"


@pytest.mark.parametrize('outcome', ['success', 'invalid', 'preview', 'refused', 'raised'])
def test_result_finalization_surrounds_every_structured_return(ws_ctx, outcome):
    trace = []
    ws_ctx.person = None
    initial = len(list(ws_ctx.workspace.ledger.events()))
    reg = _registry(_budget if outcome == 'refused' else lambda *args: ([], []),
                    _raises if outcome == 'raised' else lambda *args: [])

    def capture(ctx):
        trace.append(('before', len(list(ctx.workspace.ledger.events()))))

        def finish(obs):
            trace.append(('after', len(list(ctx.workspace.ledger.events()))))
            obs.study = 'preparation not recorded'
        return finish

    reg.result_finalizer = capture
    params = {'ntasks': 'bad'} if outcome == 'invalid' else {'preview': outcome == 'preview'}
    obs = reg.call('spend', ws_ctx, params)
    assert obs.study == 'preparation not recorded'
    assert trace == [('before', initial),
                     ('after', initial + (0 if outcome == 'invalid' else 1))]
    assert obs.ok == (outcome in ('success', 'preview'))


@pytest.mark.parametrize('when', ['capture', 'finish'])
def test_result_view_failure_preserves_action_and_reports_diagnostic(ws_ctx, when):
    initial = len(list(ws_ctx.workspace.ledger.events()))
    reg = _registry(lambda *args: ([], []))

    def capture(ctx):
        if when == 'capture':
            raise OSError('view unavailable')

        def finish(obs):
            obs.ok = False
            obs.summary = 'partial view'
            raise OSError('view unavailable')
        return finish

    reg.result_finalizer = capture
    obs = reg.call('spend', ws_ctx, {})
    assert obs.ok and obs.summary == 'submitted'
    assert obs.error is None
    assert len(list(ws_ctx.workspace.ledger.events())) == initial + 1
    assert any(f.id == 'STUDY_VIEW_FAILED' and 'view unavailable' in f.message
               for f in obs.findings)


def test_result_finalizer_sees_workspace_opened_during_call(ws_ctx):
    from myrmidon.core.tool import ToolContext

    reg = ToolRegistry()
    ctx = ToolContext()
    seen = []

    class OpenParams(BaseModel):
        pass

    @tool('open_workspace', description='Open a workspace', registry=reg, needs_workspace=False)
    def open_workspace(ctx, params: OpenParams):
        ctx.workspace = ws_ctx.workspace
        return Observation(ok=True, summary='opened')

    def capture(ctx):
        seen.append(ctx.workspace)

        def finish(obs):
            seen.append(ctx.workspace)
            assert obs.provenance_id
        return finish

    reg.result_finalizer = capture
    reg.call('open_workspace', ctx, {})
    assert seen == [None, ws_ctx.workspace]


@pytest.mark.parametrize('outcome', ['exception', 'unchanged', 'no_workspace'])
def test_result_finalizer_covers_tool_exception_and_unrecorded_returns(ws_ctx, outcome):
    from myrmidon.core.tool import ToolContext

    class LookParams(BaseModel):
        pass

    reg = ToolRegistry()
    seen = []

    @tool('look', description='Look at a running task', registry=reg)
    def look(ctx, params: LookParams):
        if outcome == 'exception':
            raise OSError('result unavailable')
        return Observation(ok=True, summary='unchanged', record=False)

    def capture(ctx):
        def finish(obs):
            seen.append((obs.ok, obs.error.code if obs.error else None, obs.provenance_id))
        return finish

    reg.result_finalizer = capture
    ctx = ToolContext() if outcome == 'no_workspace' else ws_ctx
    count = len(list(ws_ctx.workspace.ledger.events()))
    obs = reg.call('look', ctx, {})
    assert seen == [(obs.ok, obs.error.code if obs.error else None, obs.provenance_id)]
    if outcome == 'exception':
        assert obs.error.code == 'RAISED'
        assert len(list(ws_ctx.workspace.ledger.events())) == count + 1
    else:
        assert len(list(ws_ctx.workspace.ledger.events())) == count
        assert obs.provenance_id is None
        assert obs.ok == (outcome == 'unchanged')


def test_recorded_refusal_keeps_its_structured_error(ws_ctx):
    ws_ctx.person = None
    obs = _registry(_budget).call('spend', ws_ctx, {})
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    assert event.error == obs.error


def test_recorded_findings_keep_reader_evidence_for_derived_views(ws_ctx):
    finding = Finding(id='READER_DATA_UNREAD', message='one atom row could not be read',
                      sources=['system.itp'], details={
                          'file': 'system.itp', 'section': 'atoms', 'count': 1,
                          'first_row': 'bad atom row', 'reason': 'missing identity'})
    reg = _registry(lambda *args: ([finding], []))
    obs = reg.call('spend', ws_ctx, {})
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    assert event.findings == [finding]
    assert event.findings[0].details['first_row'] == 'bad atom row'


def test_recorded_blocking_findings_keep_their_kind_and_parameters(ws_ctx):
    finding = Precondition(id='INPUT_MISSING', message='input absent', needs=['source'])
    reg = _registry(lambda *args: ([finding], []))
    obs = reg.call('spend', ws_ctx, {})
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    assert isinstance(event.findings[0], Precondition)
    assert event.findings[0].needs == ['source']


# --- a call held to the choices of the study it realises -------------------------------


class _Mix(BaseModel):
    name: str
    shades: list[str]
    complete: bool = True


class _Paint(BaseModel):
    STATE_FIELDS: ClassVar[tuple[str, ...]] = ("shade",)

    target: str
    state: str | None = None
    by: str | None = None
    said: str = ""
    basis: Basis | None = None
    shade: str | None = None


@pytest.fixture
def painting(ws_ctx, monkeypatch):
    """A registry of two tools over a study: ``mix`` writes a file and states the shades
    possible for it; ``paint`` realises that choice on the file it names. ``a.txt`` has two
    possible shades and ``b.txt`` one."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.contracts import Contract
    from myrmidon.core.validation import CHOICE_KINDS, Candidate, ChoiceKind, ModelingChoice
    from myrmidon.orchestration.position import finalize_result

    monkeypatch.setitem(CHOICE_KINDS, "shade", ChoiceKind(
        name="shade", group="paint", asks=lambda subject: f"Which shade of {subject}?",
        label=str))
    registry = ToolRegistry()
    registry.result_finalizer = finalize_result

    @tool("mix", description="m", registry=registry)
    def mix(ctx, params: _Mix) -> Observation:
        root = ctx.workspace.root
        (root / params.name).write_text(params.name)
        made = ArtifactRef.from_path(root / params.name, "data", root=root)
        return Observation(ok=True, summary="mixed", artifacts=[made], choices_stated=[
            ModelingChoice(id=f"shade:{params.name}", kind="shade", subject=params.name,
                           about=made.path, complete=params.complete, candidates=tuple(
                               Candidate(key=shade, label=shade, realised_by={"shade": shade},
                                         ways=({"shade": shade}, {"shade": shade.upper()}))
                               for shade in params.shades))])

    @tool("paint", description="p", registry=registry,
          contract=Contract(realises={"shade": "target"}))
    def paint(ctx, params: _Paint) -> Observation:
        return Observation(ok=True, summary="painted", shade=params.shade)

    registry.call("mix", ws_ctx, {"name": "a.txt", "shades": ["red", "blue"]})
    registry.call("mix", ws_ctx, {"name": "b.txt", "shades": ["green"]})
    return registry, ws_ctx


def _last_event(ctx):
    return list(ctx.workspace.ledger.events())[-1]


def test_a_call_meets_the_choice_about_the_file_it_names_and_no_other(painting):
    registry, ctx = painting
    assert registry.call("paint", ctx, {"target": "b.txt"}).shade == "green"


def test_a_choice_of_one_candidate_is_settled_by_the_harness_and_asks_nothing(painting):
    registry, ctx = painting
    registry.call("paint", ctx, {"target": "b.txt"})
    (settled,) = _last_event(ctx).choices_settled
    assert (settled.by, settled.chosen) == ("method", "green")


def test_a_call_realising_an_open_choice_waits_on_the_researcher_with_its_question_and_is_no_error(
        painting):
    registry, ctx = painting
    waits = registry.call("paint", ctx, {"target": "a.txt"})
    assert (waits.ok, waits.failure, waits.error, waits.findings[0].id,
            waits.findings[0].message.splitlines()[0], _last_event(ctx).kind) == (
        False, "waiting_on_researcher", None, "CHOICE_OPEN", "Which shade of a.txt?",
        "waiting")


def test_a_choice_the_researcher_settled_is_recorded_with_their_words(painting):
    registry, ctx = painting
    made = registry.call("paint", ctx, {"target": "a.txt", "state": "blue",
                                        "by": "researcher", "said": "blue, please"})
    (settled,) = _last_event(ctx).choices_settled
    assert (made.shade, settled.by, settled.said, settled.chosen) == (
        "blue", "researcher", "blue, please", "blue")


def test_an_unattended_call_settles_an_open_choice_as_delegated(painting):
    from myrmidon.core.validation import NOBODY

    registry, ctx = painting
    ctx.unattended = True
    registry.call("paint", ctx, {"target": "a.txt", "state": "red",
                                 "basis": {"says": "the warmer one"}})
    (settled,) = _last_event(ctx).choices_settled
    assert (settled.by, settled.said, settled.basis) == ("model", NOBODY, "the warmer one")


def test_an_unattended_call_that_names_no_state_is_refused_and_does_not_wait(painting):
    registry, ctx = painting
    ctx.unattended = True
    refused = registry.call("paint", ctx, {"target": "a.txt"})
    assert (refused.failure, refused.error.code) == ("gate_refused", "CHOICE_OPEN")


def _notices(ctx, subject: str) -> int:
    from myrmidon.orchestration.spool import Inbox

    return sum(1 for note in Inbox(ctx.workspace.root).notices() if note.subject == subject)


def test_an_open_choice_a_call_waits_on_is_put_in_the_studys_inbox(painting):
    registry, ctx = painting
    registry.call("paint", ctx, {"target": "a.txt"})
    assert _notices(ctx, "shade:a.txt") == 1


def test_the_same_stop_twice_in_a_row_says_so_and_tells_the_researcher(painting):
    registry, ctx = painting
    registry.call("paint", ctx, {"target": "a.txt"})
    again = registry.call("paint", ctx, {"target": "a.txt"})
    assert ("STOPPED_AGAIN" in {f.id for f in again.findings}, _notices(ctx, "paint")) == (
        True, 1)


def test_one_state_among_ways_not_all_computed_is_not_the_methods_to_settle(painting):
    registry, ctx = painting
    registry.call("mix", ctx, {"name": "d.txt", "shades": ["grey"], "complete": False})
    assert registry.call("paint", ctx, {"target": "d.txt"}).failure == "waiting_on_researcher"


def test_a_choice_with_no_state_computed_waits_for_the_states_own_parameters(painting):
    registry, ctx = painting
    registry.call("mix", ctx, {"name": "e.txt", "shades": []})
    waits = registry.call("paint", ctx, {"target": "e.txt"})
    assert waits.findings[0].needs == ["shade", "by", "said"]


def test_a_state_given_by_its_own_parameters_is_the_candidate_they_are_of(painting):
    registry, ctx = painting
    registry.call("paint", ctx, {"target": "a.txt", "shade": "blue", "by": "researcher",
                                 "said": "blue"})
    assert _last_event(ctx).choices_settled[0].chosen == "blue"


def test_a_state_given_by_another_of_its_ways_is_that_candidate_as_given(painting):
    """A way the statement lists for the state, other than the one it is realised by."""
    registry, ctx = painting
    made = registry.call("paint", ctx, {"target": "a.txt", "shade": "BLUE",
                                        "by": "researcher", "said": "blue"})
    assert (_last_event(ctx).choices_settled[0].chosen, made.shade) == ("blue", "BLUE")


def test_a_state_named_with_another_states_parameters_is_refused(painting):
    registry, ctx = painting
    refused = registry.call("paint", ctx, {"target": "a.txt", "state": "red", "shade": "blue",
                                           "by": "researcher", "said": "red"})
    assert refused.error.code == "CHOICE_STATE_CONFLICT"


def test_a_recorded_call_that_settled_a_choice_can_be_made_again_as_recorded(painting):
    registry, ctx = painting
    registry.call("paint", ctx, {"target": "a.txt", "state": "blue", "by": "researcher",
                                 "said": "blue"})
    assert registry.call("paint", ctx, dict(_last_event(ctx).params)).ok


def test_a_file_outside_the_study_no_statement_is_about_waits_like_any_other(painting,
                                                                              tmp_path):
    registry, ctx = painting
    (tmp_path / "elsewhere.txt").write_text("x")
    waits = registry.call("paint", ctx, {"target": str(tmp_path / "elsewhere.txt"),
                                         "shade": "red"})
    assert waits.findings[0].id == "CHOICE_NOT_STATED"


def test_a_state_the_researcher_settled_stands_when_the_call_is_made_again_unattended(
        painting):
    registry, ctx = painting
    registry.call("paint", ctx, {"target": "a.txt", "state": "blue", "by": "researcher",
                                 "said": "blue"})
    recorded = dict(_last_event(ctx).params)
    ctx.unattended = True
    registry.call("paint", ctx, recorded)
    assert _last_event(ctx).choices_settled[0].by == "researcher"


def test_a_state_given_by_hand_for_an_unstated_file_stands_when_the_call_is_made_again(
        painting):
    registry, ctx = painting
    (ctx.workspace.root / "own.txt").write_text("own")
    registry.call("paint", ctx, {"target": "own.txt", "shade": "red", "by": "researcher",
                                 "said": "red"})
    recorded = dict(_last_event(ctx).params)
    ctx.unattended = True
    registry.call("paint", ctx, recorded)
    assert _last_event(ctx).choices_settled[0].by == "researcher"


def test_a_bare_call_on_an_unstated_file_waits_whatever_was_settled_for_it_before(painting):
    registry, ctx = painting
    (ctx.workspace.root / "own.txt").write_text("own")
    registry.call("paint", ctx, {"target": "own.txt", "shade": "red", "by": "researcher",
                                 "said": "red"})
    waits = registry.call("paint", ctx, {"target": "own.txt"})
    assert waits.findings[0].id == "CHOICE_NOT_STATED"


def test_a_call_naming_no_file_of_the_study_is_left_to_the_tools_own_check(painting):
    registry, ctx = painting
    assert registry.call("paint", ctx, {"target": "nope.txt"}).failure is None


def test_an_unattended_call_reporting_the_researchers_words_is_recorded_as_the_models(
        painting):
    registry, ctx = painting
    ctx.unattended = True
    registry.call("paint", ctx, {"target": "a.txt", "state": "red", "by": "researcher",
                                 "said": "red", "basis": {"says": "warm"}})
    assert _last_event(ctx).choices_settled[0].by == "model"


def test_a_successful_call_between_two_stops_clears_the_repeat(painting):
    registry, ctx = painting
    registry.call("paint", ctx, {"target": "a.txt"})
    registry.call("mix", ctx, {"name": "c.txt", "shades": ["grey"]})
    again = registry.call("paint", ctx, {"target": "a.txt"})
    assert "STOPPED_AGAIN" not in {f.id for f in again.findings}


def _stops_without_an_exit(path) -> list[int]:
    """The lines of ``path`` that build a stopping finding (a ``Precondition`` or a
    ``Theirs``) naming neither a ``suggestion`` nor ``needs``."""
    import ast

    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", getattr(node.func, "attr", None))
        kw = {k.arg for k in node.keywords}
        if name in ("Precondition", "Theirs") and None not in kw and not (
                {"suggestion", "needs"} & kw):
            out.append(node.lineno)
    return out


def test_every_stop_names_a_call_that_would_be_accepted():
    from pathlib import Path

    src = Path(__file__).parents[3] / "src" / "myrmidon"
    assert {str(p.relative_to(src)): lines for p in sorted(src.rglob("*.py"))
            if (lines := _stops_without_an_exit(p))} == {}


class _Walk(Booking):
    def walks(self) -> bool:
        return True


def test_a_call_that_walks_is_not_itself_held_at_the_gate(ws_ctx):
    """Its steps are the tool's own calls, each held there."""
    asked = []
    reg = ToolRegistry()
    reg.submission_gate = lambda ctx, params, name: (asked.append(name), ([], []))[1]

    @tool("stride", description="x", registry=reg, expensive=True)
    def stride(ctx, params: _Walk) -> Observation:
        precheck(ctx, [])
        return Observation(ok=True, summary="walked")

    assert (reg.call("stride", ws_ctx, {}).ok, asked) == (True, [])
