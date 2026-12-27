"""The tools the model is shown: the profile's membership, what the server exposes, and the
text a model reads holding to it."""

import ast
import json
import re
from pathlib import Path

import pytest

import myrmidon
from myrmidon.config import MyrmidonConfig
from myrmidon.core.study_spec import workflow, workflows
from myrmidon.engines.discovery import EngineInfo
from myrmidon.tools.profiles import NAMED, OUTLINE, _file, brief, exposed, profiles, shown

SRC = Path(myrmidon.__file__).parent


@pytest.fixture
def registry():
    import myrmidon.tools as basic
    from myrmidon.core.tool import REGISTRY

    basic.register_all()
    return REGISTRY


@pytest.fixture
def hidden(registry) -> re.Pattern:
    """A pattern matching the name of any registered tool the default profile does not show."""
    names = {s.name for s in registry.specs()} - shown(MyrmidonConfig().tool_profile)
    return re.compile(r"\b(" + "|".join(sorted(names)) + r")\b")


def test_every_tool_a_profile_names_is_registered(registry):
    registered = {s.name for s in registry.specs()}
    for sets in [profiles(), *(w.phase_tools or {} for w in workflows())]:
        assert {t for tools in sets.values() for t in tools} <= registered
    # a tool a session is given in outline or by name is one of its role's, and one of the two
    for session in _file()[OUTLINE] | _file()[NAMED]:
        role = session if session.startswith("lead_") else session.split("_")[0]
        outlined, named = brief(session)
        assert (outlined | named) - set(profiles()[role]) == outlined & named == set(), session


# The text a model reads names only tools it is shown (a person's command line in cli/ is
# the person's, not the model's).
MESSAGE_FIELDS = {"suggestion", "hint", "message", "means", "summary", "assumption"}


def _message_literals(tree: ast.AST):
    """Every string literal a finding, an error or an observation is built with: the value
    of a keyword or a variable named for one of its message fields, and the message and hint
    of `failed(code, message, hint)`."""
    for node in ast.walk(tree):
        values = []
        if isinstance(node, ast.keyword) and node.arg in MESSAGE_FIELDS:
            values.append(node.value)
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in MESSAGE_FIELDS for t in node.targets):
            values.append(node.value)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "failed":
            values += node.args[1:3]
        for value in values:
            yield from (c for c in ast.walk(value)
                        if isinstance(c, ast.Constant) and isinstance(c.value, str))


def test_no_finding_or_error_in_the_source_names_a_tool_the_model_is_not_shown(hidden):
    named = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel.startswith("cli/"):
            continue
        for literal in _message_literals(ast.parse(path.read_text())):
            named += [f"{rel}:{literal.lineno} {m}" for m in hidden.findall(literal.value)]
    assert named == []


def test_no_shown_tool_description_names_a_tool_the_model_is_not_shown(registry, hidden):
    named = []
    for spec in registry.specs():
        if spec.name in shown("study"):
            text = spec.description + json.dumps(spec.params_model.model_json_schema())
            named += [f"{spec.name}: {m}" for m in hidden.findall(text)]
    assert named == []


def test_the_guidance_and_skills_name_no_tool_the_model_is_not_shown(hidden):
    from myrmidon.knowledge.docs import study_skills, topics

    files = [SRC / "server" / "guidance.md", *study_skills(), *topics().values()]
    named = [f"{f.relative_to(SRC)}: {m}" for f in files
             for m in hidden.findall(f.read_text())]
    assert named == []


#: the tools that write a study's files, record in it, prepare a stage or book a run
CHANGES_A_STUDY = {"protocol_write", "mandate_write", "stage_prepare", "stage_run",
                   "job_cancel", "file_write", "script_run", "study_report",
                   "decision_record", "system_build", "ligand_parametrize", "qm_region"}


STAGE_ACTIONS = {"stage_prepare", "stage_run"}
FITTING_TOOLS = {"force_matching_dataset", "force_matching_fit", "force_matching_evaluate"}


@pytest.mark.parametrize("profile,dispatch,engines,tools,visible", [
    pytest.param("operator", True, (), STAGE_ACTIONS, STAGE_ACTIONS, id="operator-dispatch"),
    pytest.param("operator", False, (), STAGE_ACTIONS, set(), id="operator-profile"),
    pytest.param("study", False, (), STAGE_ACTIONS, STAGE_ACTIONS, id="study-profile"),
    pytest.param("study", False, ("gromacs", "mimicpy"), FITTING_TOOLS, FITTING_TOOLS,
                 id="single-task-without-a-study"),
])
def test_a_profile_exposes_its_tools_without_a_study(registry, profile, dispatch, engines,
                                                   tools, visible):
    available = {name: EngineInfo(name=name, available=True) for name in engines}
    names = {s.name for s in exposed(registry, available, profile, operator_dispatch=dispatch)}
    assert names & tools == visible


def test_the_critic_profile_reads_a_study_and_changes_nothing(registry):
    from myrmidon.orchestration.conductor import (
        POST_ANALYSIS_REFEREE_PROMPT,
        PRE_SPEND_CRITIC_PROMPT,
    )

    critic = shown("critic")
    assert critic < shown("study") and critic & CHANGES_A_STUDY == set()
    assert [s.name for s in registry.specs() if s.name in critic and s.expensive] == []
    unshown = re.compile(r"\b(" + "|".join(
        sorted({s.name for s in registry.specs()} - critic)) + r")\b")
    assert unshown.findall(PRE_SPEND_CRITIC_PROMPT + POST_ANALYSIS_REFEREE_PROMPT) == []


@pytest.mark.parametrize("role,profile", [("lead", "study"), ("operator", "operator")])
def test_a_role_is_told_in_short_of_tools_it_is_shown_alone(registry, role, profile):
    from myrmidon.knowledge.docs import topics
    from myrmidon.orchestration.prompts import role_instructions

    text = role_instructions(role)
    offered = shown(profile) | (shown("critic") if role == "operator" else set())
    unshown = {s.name for s in registry.specs()} - offered
    assert (len(text.splitlines()) <= 90, unshown & set(re.findall(r"\w+", text)),
            set(re.findall(r"topic=([\w-]+)", text)) <= set(topics())) == (True, set(), True)


# (a tool, its default and QM/MM phases, its placement phases, the phases that give it in
# outline, those that give it by name): a force-matching study assembles, fits and freezes once
# its approved reference has run, at a check or in the analysis; a QM region is read again, and
# a locked length revised by a mandate revision, at a check; the lab's listings serve every
# phase. The tools a phase's work turns on are given whole: the proposal writes the protocol
# and the mandate, a check runs stages, the analysis measures and reports.
EVERY = {"setup", "running", "analysis", "report"}
WRITING = {"analysis", "report"}


@pytest.mark.parametrize(("tool", "phases", "placement", "outline", "name"), [
    ("force_matching_dataset", EVERY, set(), set(), EVERY),
    ("force_matching_fit", EVERY, set(), set(), EVERY),
    ("force_matching_evaluate", EVERY, set(), set(), EVERY),
    ("snapshot_select", EVERY, EVERY, set(), EVERY),
    ("qm_region", EVERY, set(), set(), EVERY),
    ("system_build", {"setup"}, {"setup"}, {"setup"}, set()),
    ("mandate_write", EVERY, EVERY, set(), EVERY - {"setup"}),
    ("protocol_write", EVERY, EVERY, {"running"}, WRITING),
    ("study_attention", EVERY, EVERY, set(), set()),
    ("study_list", EVERY, EVERY, set(), set()),
    ("observable_measure", EVERY, EVERY, {"running"}, {"setup"}),
    ("study_report", WRITING, WRITING, set(), set()),
    ("stage_run", {"running"}, {"running"}, set(), set()),
])
def test_each_phase_of_the_lead_offers_the_tools_its_skills_use_there(
        registry, tool, phases, placement, outline, name):
    from myrmidon.tools.profiles import LEAD_PHASE, lead_phases, phases_showing

    assert lead_phases() == ["setup", "running", "analysis", "report"]
    assert set(phases_showing(tool)) == phases
    assert set(phases_showing(tool, workflow("qmmm"))) == phases
    assert (tool in shown("qmmm")) == bool(phases)
    assert set(phases_showing(tool, workflow("force_matching"))) == phases
    assert set(phases_showing(tool, workflow("ligand_placement"))) == placement
    given = {p: brief(LEAD_PHASE + p) for p in lead_phases()}
    assert {p for p, (outlined, _) in given.items() if tool in outlined} == outline
    assert {p for p, (_, named) in given.items() if tool in named} == name


def test_a_workflows_own_tools_are_in_outline_for_its_studies(registry):
    assert "force_matching_fit" in brief("lead_running", workflow("force_matching"))[0]


@pytest.mark.parametrize("kind,omitted", [
    ("qmmm", set()),
    ("force_matching", set()),
    ("ligand_placement", {"qm_region", "force_matching_dataset", "force_matching_fit",
                          "force_matching_evaluate"}),
], ids=["qmmm", "force_matching", "placement"])
@pytest.mark.parametrize("phase", sorted(EVERY))
def test_a_workflows_phase_set_replaces_the_default_for_its_studies(ws_ctx, kind, omitted, phase):
    from myrmidon.core.mandate import Mandate, Pin, write_mandate
    from myrmidon.orchestration.spec import archive_spec
    from myrmidon.server.agent.loop import AgentLoop

    ws = ws_ctx.workspace
    text = (SRC / "workflows" / kind / "specs" / f"{kind}.yaml").read_text()
    pin = Pin(path=archive_spec(ws, text), sha256="")
    write_mandate(ws, Mandate(question="Compare states", system_pins=[pin]))
    ws_ctx.engines["viz"] = EngineInfo(name="viz", available=True)
    lead = AgentLoop("fake", ws_ctx)
    lead.phase = phase
    names = {s["function"]["name"] for s in lead._all_tools()}
    assert names == shown("lead_" + phase) - omitted
    assert {"study_list", "study_attention"} <= names
    assert ("study_create" in names) == (phase == "setup")


@pytest.mark.parametrize("blinded", [False, True])
def test_external_lookup_follows_the_study_through_reopen(ws_ctx, registry, monkeypatch, blinded):
    import httpx
    from tests.unit.workflows.test_ligand_placement import _placement_spec

    from myrmidon.core.workspace import Workspace
    from myrmidon.orchestration.spec import build_spec
    from myrmidon.server.agent.loop import AgentLoop
    from myrmidon.server.mcp_server import exposed_tools

    requests = []

    def offline(url, **kwargs):
        requests.append(url)
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", offline)
    spec = _placement_spec(**{"design.blinded": blinded})
    ws = ws_ctx.workspace
    assert not build_spec(ws_ctx, spec, "").ok  # awaiting a local receptor
    ws_ctx.workspace = Workspace.open(ws.root)
    offered = {s.name for s in exposed_tools(ws_ctx)}
    lead = AgentLoop("fake", ws_ctx)
    lead.phase = "setup"
    setup = {s["function"]["name"] for s in lead._all_tools()}
    calls = {"lookup": {"source": "ligand", "query": "LIG"}, "fetch_pdb": {"pdb_id": "1abc"}}
    results = [registry.call(name, ws_ctx, params) for name, params in calls.items()]
    events = [e for e in ws.ledger.events() if e.tool in calls]
    wanted = set() if blinded else set(calls)
    code = "EXTERNAL_LOOKUP_DISABLED" if blinded else "RCSB_REQUEST_FAILED"
    assert (offered & calls.keys(), setup & calls.keys(), len(requests)) == (
        wanted, wanted, len(wanted))
    assert [(r.provenance_id, r.error.code) for r in results] == [
        (e.event_id, code) for e in events]
    assert [e.error.code for e in events] == [code, code]
