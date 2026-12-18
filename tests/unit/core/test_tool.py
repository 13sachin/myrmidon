"""The step runner and the registry's gate on a booking tool: a step recorded alike from
Python and through its tool, whose finding a call may accept, and a check that raises."""

import json
from typing import ClassVar, Literal

import pytest
from pydantic import BaseModel

from myrmidon.core.observation import Observation
from myrmidon.core.tool import REGISTRY, ToolRegistry, ToolSpec, precheck, recorded, tool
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

    @tool(description="x", registry=reg)
    @recorded("spend", expensive=True, gate=gate)
    def spend(ctx, params: Booking) -> Observation:
        precheck(ctx, check(ctx, params))
        return Observation(ok=True, summary="submitted")

    return reg


# --- one step, recorded alike from Python and through its tool ----------------------------


class _Copied(BaseModel):
    source: str
    target: str


@recorded("runner_copy")
def _copy(ctx, request: _Copied) -> Observation:
    from myrmidon.core.artifacts import ArtifactRef

    target = ctx.workspace.root / request.target
    target.write_text((ctx.workspace.root / request.source).read_text())
    return Observation(ok=True, summary="copied",
                       artifacts=[ArtifactRef.from_path(target, "file", root=ctx.workspace.root)])


@recorded("runner_nested")
def _nested(ctx, request: _Copied) -> Observation:
    _copy(ctx, _Copied(source=request.source, target="mid.txt"))
    return _copy(ctx, _Copied(source="mid.txt", target=request.target))


@recorded("runner_book", expensive=True)
def _book(ctx, request: Booking) -> Observation:
    precheck(ctx, [])
    return Observation(ok=True, summary="booked")


_COPIER = ToolRegistry()


@tool(_copy, description="copy", registry=_COPIER)
def _copy_tool(ctx, params: _Copied) -> Observation:
    return _copy(ctx, params)


_CALLS = {
    "registry": lambda ctx: _COPIER.call("runner_copy", ctx, {"source": "in.txt",
                                                             "target": "out.txt"}),
    "python": lambda ctx: _copy(ctx, _Copied(source="in.txt", target="out.txt")),
    "nested": lambda ctx: _nested(ctx, _Copied(source="in.txt", target="out.txt")),
    "ungated": lambda ctx: _book(ctx, Booking()),
}
_COPY = ("runner_copy", {"source": "in.txt", "target": "out.txt"}, ["in.txt"], ["out.txt"],
         "call", None)


# (how the step is reached; each event the call writes: its step, parameters, the inputs and
# outputs it hashed, its kind and its error's code)
@pytest.mark.parametrize("how, written", [
    ("registry", [_COPY]),
    ("python", [_COPY]),
    ("nested", [("runner_copy", {"source": "in.txt", "target": "mid.txt"}, ["in.txt"],
                 ["mid.txt"], "call", None),
                ("runner_copy", {"source": "mid.txt", "target": "out.txt"}, ["mid.txt"],
                 ["out.txt"], "call", None),
                ("runner_nested", {"source": "in.txt", "target": "out.txt"}, ["in.txt"],
                 ["out.txt"], "call", None)]),
    ("ungated", [("runner_book", {"ntasks": 1, "preview": False}, [], [], "gate_refused",
                  "BOOKING_UNGATED")]),
])
def test_a_step_is_recorded_alike_however_it_is_reached(ws_ctx, how, written):
    import hashlib

    ws = ws_ctx.workspace
    (ws.root / "in.txt").write_text("atoms\n")
    _CALLS[how](ws_ctx)
    hashed = {hashlib.sha256((ws.root / p).read_bytes()).hexdigest()
              for p in ("in.txt", "mid.txt", "out.txt") if (ws.root / p).is_file()}
    events = [e for e in ws.ledger.events() if e.tool.startswith("runner_")]
    assert [(e.tool, e.params, [r.path for r in e.inputs], [r.path for r in e.outputs],
             e.kind, e.error.code if e.error else None) for e in events] == written
    assert {r.sha256 for e in events for r in (*e.inputs, *e.outputs)} <= hashed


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
    problem, = obs.findings
    assert problem.means and problem.suggestion
    assert problem.details["received"] == OSError.__name__
    assert not ws_ctx.workspace.ledger.get(obs.provenance_id).findings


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

    @tool(description="c", registry=registry)
    @recorded("copy_file", contract=Contract(consumes={"source": "data"}))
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


#: the most characters a tool's result adds to a conversation, on the study the walk
#: below makes: a result that outgrows its row is a slower session, said here first. The
#: mandate shows the running-job watch terms the approval binds, the defaults included.
RESULT_CEILINGS = {"file_write": 600, "decision_record": 450, "mandate_show": 3200,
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
    call("decision_record", {"category": "protocol", "subject": "nvt",
                             "choice": "keep the thermostat",
                             "basis": {"says": "the template's coupling suits the system"}})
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
    # objects written as the JSON text holding them, at any depth
    ({"overrides": '{"nstlist": "20"}'}, {"overrides": {"nstlist": "20"}}),
    ({"basis": '{"name": "em"}'}, {"basis": {"name": "em"}}),
    ({"basis": "null"}, {"basis": None}),
    ({"stages": '[{"name": "em"}]'}, {"stages": [{"name": "em"}]}),
    ({"stages": ['{"name": "em", "overrides": "{\\"nstlist\\": \\"10\\"}"}']},
     {"stages": [{"name": "em", "overrides": {"nstlist": "10"}}]}),
    ({"overrides": "{not json"}, {"overrides": "{not json"}),
    # a word a Literal names stays that word beside a list of pairs
    ({"bonds": "as_found"}, {"bonds": "as_found"}),
    ({"bonds": "none"}, {"bonds": "none"}),
    ({"bonds": '[["A:6", "A:127"]]'}, {"bonds": [["A:6", "A:127"]]}),
]


class _Stated(BaseModel):
    name: str
    overrides: dict[str, str] = {}


@pytest.mark.parametrize("given,read", SPELLINGS)
def test_a_parameter_spelled_as_a_string_is_read_as_meant(given, read):
    from pydantic import BaseModel

    from myrmidon.core.tool import lenient

    class Params(BaseModel):
        question: str = ""
        questions: list[str] = []
        concentration_mol_l: float | None = 0.15
        overrides: dict[str, str] = {}
        basis: _Stated | None = None
        stages: list[_Stated] = []
        bonds: Literal["as_found", "none"] | list[tuple[str, str]] = "as_found"

    assert lenient(Params, given) == read


@pytest.mark.parametrize("field,published", [
    ("stage", {"$ref": "#/$defs/_Stated"}),
    ("stages", {"type": "array", "items": {"$ref": "#/$defs/_Stated"}}),
    ("basis", {"anyOf": [{"$ref": "#/$defs/_Stated"}, {"type": "string"}]}),
    ("questions", {"type": "array", "items": {"type": "string"}, "maxItems": 3}),
])
def test_the_published_schema_is_the_fields_own_type(field, published):
    """A tool's published schema is each field's own type and constraints: an object or a
    list of objects admits no string spelling the field's type does not name."""
    from mcp.server.mcpserver.utilities.func_metadata import func_metadata
    from pydantic import Field

    from myrmidon.server.mcp_server import _make_handler

    class Params(BaseModel):
        stage: _Stated
        stages: list[_Stated] = []
        basis: _Stated | str = ""
        questions: list[str] = Field(default=[], max_length=3)

    spec = ToolSpec(name="t", description="t", params_model=Params)
    schema = func_metadata(_make_handler(spec)).arg_model.model_json_schema()
    got = {k: v for k, v in schema["properties"][field].items()
           if k not in ("title", "description", "default")}
    assert got == published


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

    @tool(description="s", registry=registry)
    @recorded("stage_beside", contract=Contract(consumes={"simulated": "data", "real": "data"}))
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


def _inspected(ws_ctx, mdp: str, writes: bool) -> Observation:
    """A call of a step whose contract declares an energy file when its mdp writes energies,
    on an mdp of ``mdp``; the step records one when ``writes``."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.contracts import Contract, Produces

    registry = ToolRegistry()

    @tool(description="inspect", registry=registry)
    @recorded("inspect_outputs", contract=Contract(
        consumes={"source": "mdp"}, produces=(Produces("energy", when="source.energies"),)))
    def inspect_outputs(ctx, params: _Copy) -> Observation:
        target = ctx.workspace.root / params.target
        target.write_text("energies\n")
        return Observation(ok=True, summary="inspected", artifacts=[
            ArtifactRef.from_path(target, "energy", root=ctx.workspace.root)][:int(writes)])

    (ws_ctx.workspace.stage("input") / "run.mdp").write_text(mdp)
    return registry.call("inspect_outputs", ws_ctx,
                         {"source": "01_input/run.mdp", "target": "ener.edr"})


def test_output_contract_preserves_unread_input_properties(ws_ctx):
    obs = _inspected(ws_ctx, "nstenergy = bad\n", writes=False)
    assert obs.ok
    assert [f.id for f in obs.findings] == ["READER_DATA_UNREAD"]
    assert obs.model_dump()["findings"][0]["details"]["file"] == str(
        ws_ctx.workspace.resolve("01_input/run.mdp"))
    assert obs.findings[0].details["first_row"] == "bad"


# (the mdp the step read, whether the step recorded the energy file, what the call says): a
# kind the contract declares under the inputs as read and the step did not record is said;
# one the inputs do not call for is owed nothing
@pytest.mark.parametrize("mdp,writes,ids", [
    ("nstenergy = 100\n", False, ["CONTRACT_OUTPUT_MISSING"]),
    ("nstenergy = 100\n", True, []),
    ("nstenergy = 0\n", False, []),
])
def test_a_kind_the_contract_declares_and_the_step_did_not_record_is_said(ws_ctx, mdp, writes,
                                                                          ids):
    obs = _inspected(ws_ctx, mdp, writes)
    assert (obs.ok, [f.id for f in obs.findings]) == (True, ids)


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

    @tool(description='Open a workspace', registry=reg)
    @recorded('open_workspace', needs_workspace=False)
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

    @tool(description='Look at a running task', registry=reg)
    @recorded('look')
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


# --- a stop made again --------------------------------------------------------------


class _Target(BaseModel):
    target: str


@pytest.fixture
def stopping(ws_ctx):
    """A registry of two tools over a study: ``check`` is refused for a target that is not
    there; ``touch`` writes one."""
    from myrmidon.orchestration.position import finalize_result

    registry = ToolRegistry()
    registry.result_finalizer = finalize_result

    @tool(description="c", registry=registry)
    @recorded("check")
    def check(ctx, params: _Target) -> Observation:
        precheck(ctx, [] if (ctx.workspace.root / params.target).is_file() else [
            Precondition(id="TARGET_ABSENT", message=f"no {params.target}",
                         needs=["target"])])
        return Observation(ok=True, summary="checked")

    @tool(description="t", registry=registry)
    @recorded("touch")
    def touch(ctx, params: _Target) -> Observation:
        (ctx.workspace.root / params.target).write_text("x")
        return Observation(ok=True, summary="touched")

    return registry, ws_ctx


def _notices(ctx, subject: str) -> int:
    from myrmidon.orchestration.continuation import Inbox

    return sum(1 for note in Inbox(ctx.workspace.root).notices() if note.subject == subject)


# (the calls between two identical refused ones, whether the second says it stopped again
# and the researcher is told): a successful call between them clears the repeat
REPEATS = [([], True), ([("touch", "b.txt")], False)]


@pytest.mark.parametrize("between,again", REPEATS)
def test_the_same_stop_twice_in_a_row_says_so_and_tells_the_researcher(stopping, between,
                                                                        again):
    registry, ctx = stopping
    registry.call("check", ctx, {"target": "a.txt"})
    for name, target in between:
        registry.call(name, ctx, {"target": target})
    second = registry.call("check", ctx, {"target": "a.txt"})
    assert ("STOPPED_AGAIN" in {f.id for f in second.findings}, _notices(ctx, "check")) == (
        again, int(again))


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




def test_invalid_fields_show_the_schema_at_each_location(ctx):
    call = {"kind": "other", "wait_seconds": -1, "args": [2]}
    obs = REGISTRY.call("script_run", ctx, call)
    assert obs.error.code == "INVALID_PARAMS"
    problems = {f.details["field"]: f.details for f in obs.findings}
    assert set(problems) == {"kind", "wait_seconds", "args.0"}
    assert problems["wait_seconds"]["expected"]["minimum"] == 0
    assert problems["args.0"]["received"] == 2
    assert problems["kind"]["example"] in problems["kind"]["expected"]["enum"]
    fixed = {name: p["example"] for name, p in problems.items()}
    fixed["args"] = [fixed.pop("args.0")]
    REGISTRY.params_model("script_run").model_validate(fixed, strict=True)


def test_rejected_fields_inside_a_string_encoded_object_use_its_own_schema(ctx):
    call = dict(category="analysis", subject="time", choice="start", by="model",
                basis=dict(says="evidence", references=[
                    dict(kind="event", reff="ev-none", claim="missing")]))
    obs = REGISTRY.call("decision_record", ctx, call)
    missing, extra = [f.details for f in obs.findings if f.id == "INVALID_PARAMS"]
    assert extra["field"] == "basis.references.0.reff" and extra["nearest"] == "ref"
    assert extra["expected"] == missing["expected"]
    assert extra["expected"]["type"] == "string" and isinstance(extra["example"], str)


@pytest.mark.parametrize("call,kind,length", [
    ({"env": {"TOKEN": ["hidden"]}}, "list", 1),
    ({"env": {"OPTION": ["hidden"]}}, "list", 1),
    ({"kind": {"api_key": "hidden"}}, "str", 6),
])
def test_received_masks_credentials(ctx, call, kind, length):
    obs = REGISTRY.call("script_run", ctx, call)
    problem, = obs.findings
    assert "hidden" not in obs.model_dump_json()
    value = problem.details["received"]
    assert value.get("api_key", value) == {"type": kind, "length": length}


def test_received_limits_observation_details(ctx):
    value = "a" * 100_000
    obs = REGISTRY.call("script_run", ctx, {"kind": value})
    details = json.loads(obs.model_dump_json())["findings"][0]["details"]
    assert len(json.dumps(details)) < 2048
    assert details["received"]["length"] == len(value)
    assert value.startswith(details["received"]["preview"])


def test_examples_follow_the_rejected_union_branch(ctx):
    obs = REGISTRY.call("protocol_write", ctx, {"stages": [
        {"name": "heat", "kind": "molecular_dynamics", "temperature_k": "bad"}]})
    examples = {f.details["field"].split(".")[-1]: f.details["example"] for f in obs.findings}
    assert isinstance(examples["float"], (int, float))
    assert isinstance(examples["Ramp"], dict)
