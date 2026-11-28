"""Source boundaries with exact, shrinking inventories of existing exceptions."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[2] / 'src' / 'myrmidon'

# Each count is exact: a removed violation must remove its exception as well.
ENGINE_PLACES = {}
TOOL_PLACES = {}
#: where a file name of an engine's suffix still stands in engine-blind code: structure and
#: coordinate files the shared readers and tools write or read by their format
GRAMMAR_PLACES = {'analysis/trajectory.py': 1, 'analysis/selection.py': 2,
                  'analysis/snapshots.py': 3,
                  'analysis/measure.py': 1, 'analysis/viz/session.py': 1}


def _strings(text):
    tree = ast.parse(text)
    excluded = set()
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.body and isinstance(node.body[0], ast.Expr)):
            excluded.add(id(node.body[0].value))
        if isinstance(node, ast.keyword) and node.arg == 'description':
            excluded.update(id(n) for n in ast.walk(node.value))
        if _declares_a_step(node):  # the name the ledger records the step under
            excluded.add(id(node.args[0]))
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and id(node) not in excluded]


def _declares_a_step(node) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == 'recorded' and bool(node.args))


def _registry_calls(path) -> int:
    return sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
               and node.func.attr == 'call' and isinstance(node.func.value, ast.Name)
               and node.func.value.id in ('REGISTRY', 'registry')
               for node in ast.walk(ast.parse(path.read_text())))


def _engine_names():
    tree = ast.parse((SRC / 'engines/registry.py').read_text())
    return set(next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == '_ADAPTERS' for t in node.targets)))


def _tool_names():
    names = set()
    for path in SRC.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ('tool', 'recorded') and node.args
                    and isinstance(node.args[0], ast.Constant)):
                names.add(node.args[0].value)
    return names


def _blind_tool(relative, names):
    """A tool module that is no engine's own (tools/gromacs.py is GROMACS's)."""
    return relative.parts[0] == 'tools' and relative.stem not in names


def _engine_places():
    names = _engine_names()
    found = {}
    for path in sorted(SRC.rglob('*.py')):
        relative = path.relative_to(SRC)
        if relative.parts[0] == 'engines' or (relative.parts[0] == 'tools'
                                              and not _blind_tool(relative, names)):
            continue
        count = sum(value in names for value in _strings(path.read_text()))
        if count:
            found[str(relative)] = count
    return found


def _tool_places():
    names = _tool_names()
    return {str(path.relative_to(SRC)): count
            for path in sorted((SRC / 'orchestration').rglob('*.py'))
            if (count := sum(value in names for value in
                             _strings(path.read_text())))}


def _engine_grammar():
    """(each term an engine's observable reader reads by, each input suffix an engine
    declares)."""
    from myrmidon.analysis.observables import OBSERVABLES
    from myrmidon.engines.registry import adapters

    terms = {r.term for a in adapters() if a.observable_reader for name in OBSERVABLES
             if (r := a.observable_reader(name)) is not None}
    return terms, {s for a in adapters() for s in (a.input_suffixes or {})}


def _grammar_places():
    terms, suffixes = _engine_grammar()
    names = _engine_names()
    found = {}
    for path in sorted(SRC.rglob('*.py')):
        relative = path.relative_to(SRC)
        if not (_blind_tool(relative, names) or relative.parts[0] == 'analysis'):
            continue
        count = sum(value in terms or (' ' not in value
                                       and value.lower().endswith(tuple(suffixes)))
                    for value in _strings(path.read_text()))
        if count:
            found[str(relative)] = count
    return found


def _assert_listed(actual, listed):
    assert actual == listed


def test_no_engine_is_named_outside_its_owners():
    _assert_listed(_engine_places(), ENGINE_PLACES)


def test_no_engine_grammar_outside_the_engines():
    """No engine's term label or file suffix in the engine-blind tools or the analysis,
    beyond the places listed."""
    _assert_listed(_grammar_places(), GRAMMAR_PLACES)


def test_orchestration_branches_on_no_tool_name():
    _assert_listed(_tool_places(), TOOL_PLACES)


def test_no_package_below_the_tools_calls_up_into_them():
    """Below tools/, a step calls the step it needs directly: no call goes back up through
    the registry."""
    below = ('core', 'knowledge', 'engines', 'analysis', 'execution', 'orchestration')
    assert {str(path.relative_to(SRC)) for package in below
            for path in (SRC / package).rglob('*.py') if _registry_calls(path)} == set()


@pytest.mark.parametrize('module', [
    'myrmidon.execution.prepare', 'myrmidon.execution.jobs', 'myrmidon.analysis.measure',
    'myrmidon.orchestration.walk', 'myrmidon.orchestration.mandate_compile',
    'myrmidon.engines.gromacs.adapter', 'myrmidon.engines.mimic.adapter'])
def test_a_step_imports_from_python_without_the_tools(module):
    """The deterministic packages are the SDK: each imports in a fresh interpreter on its
    own, and none of them loads the tools."""
    import subprocess
    import sys

    code = f'import {module}, sys; assert "myrmidon.tools" not in sys.modules'
    assert subprocess.run([sys.executable, '-c', code], capture_output=True).returncode == 0
