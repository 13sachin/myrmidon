"""The tools the model is shown: the profile's membership, what the server exposes, and the
text a model reads holding to it."""

import ast
import json
import re
from pathlib import Path

import pytest

import myrmidon
from myrmidon.config import MyrmidonConfig
from myrmidon.errors import MyrmidonError
from myrmidon.knowledge.tool_profiles import exposed, profiles, shown

SRC = Path(myrmidon.__file__).parent

#: the supported study surface
STUDY = {
    "study_create", "study_open", "study_report", "journal_write",
    "fetch_pdb", "structure_select", "ligand_parametrize", "system_build",
    "protocol_lookup", "protocol_preview", "mandate_write", "mandate_show",
    "stage_prepare", "stage_run", "job_status", "job_cancel", "run_diagnose",
    "observable_measure", "qm_region", "snapshot_select", "dataset_collect",
    "skill_lookup", "inputset_lookup", "knowledge_search", "lookup", "tool_lookup",
    "file_read", "file_write", "file_check", "script_run", "doctor",
    "viz_open", "viz_command",
}

#: registered, called by the harness or a person, never shown: the steps system_build takes,
#: what stage_prepare and the collector call, and the session summary
NOT_SHOWN = ["inputset_apply", "trajectory_join", "session_summary", "complex_assemble",
             "gmx_pdb2gmx", "gmx_editconf", "gmx_solvate", "gmx_genion", "gmx_genrestr",
             "gmx_make_ndx"]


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


def test_the_default_profile_is_the_study_surface():
    assert MyrmidonConfig().tool_profile == "study"


def test_the_study_profile_shows_the_study_surface():
    assert shown("study") == STUDY


def test_qmmm_profile_keeps_the_study_tools_without_dataset_fitting_tools():
    assert shown("qmmm") == STUDY - {"dataset_collect"}


@pytest.mark.parametrize("name", NOT_SHOWN)
def test_the_study_profile_does_not_show_a_step_or_the_harness_plumbing(name):
    assert name not in shown("study")


@pytest.mark.parametrize("name", NOT_SHOWN)
def test_a_tool_the_study_profile_does_not_show_stays_registered(registry, name):
    assert name in {s.name for s in registry.specs()}


def test_every_tool_a_profile_names_is_registered(registry):
    registered = {s.name for s in registry.specs()}
    assert [t for tools in profiles().values() for t in tools if t not in registered] == []


@pytest.fixture
def every_engine(registry):
    """Every engine any registered tool requires, present."""
    from myrmidon.engines.discovery import EngineInfo

    names = {e for s in registry.specs() for e in s.requires}
    return {n: EngineInfo(name=n, path=n, version="1", available=True) for n in names}


def test_the_model_is_exposed_exactly_the_profile_when_every_engine_is_present(
        registry, every_engine):
    assert {s.name for s in exposed(registry, every_engine, "study")} == shown("study")


def test_profile_all_exposes_every_registered_tool_when_every_engine_is_present(
        registry, every_engine):
    assert exposed(registry, every_engine, "all") == registry.specs()


def test_an_undefined_profile_is_refused():
    with pytest.raises(MyrmidonError):
        shown("nonesuch")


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
        if rel.startswith("cli/") or rel == "cli_call.py":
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
    files = [SRC / "server" / "guidance.md", *sorted((SRC / "knowledge" / "skills").rglob(
        "SKILL.md"))]
    named = [f"{f.relative_to(SRC)}: {m}" for f in files
             for m in hidden.findall(f.read_text())]
    assert named == []
