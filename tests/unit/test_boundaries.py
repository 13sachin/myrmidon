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
                  'analysis/snapshots.py': 3, 'execution/tools_files.py': 2,
                  'analysis/measure.py': 1, 'execution/tools_stage.py': 1,
                  'engines/structure/tools_structure.py': 1, 'analysis/tools_viz.py': 1}


def _strings(text, *, registry_calls=False):
    tree = ast.parse(text)
    excluded = set()
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.body and isinstance(node.body[0], ast.Expr)):
            excluded.add(id(node.body[0].value))
        if isinstance(node, ast.keyword) and node.arg == 'description':
            excluded.update(id(n) for n in ast.walk(node.value))
        if (registry_calls and isinstance(node, ast.Call) and node.args
                and isinstance(node.func, ast.Attribute) and node.func.attr == 'call'
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in ('REGISTRY', 'registry')):
            excluded.add(id(node.args[0]))
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and id(node) not in excluded]


def _engine_names():
    tree = ast.parse((SRC / 'engines/registry.py').read_text())
    return set(next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == '_ADAPTERS' for t in node.targets)))


def _tool_names():
    names = set()
    for path in SRC.rglob('tools_*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == 'tool' and node.args
                    and isinstance(node.args[0], ast.Constant)):
                names.add(node.args[0].value)
    return names


def _blind_tool(relative, names):
    """A tool module outside an engine's own package."""
    return relative.name.startswith('tools_') and not (
        relative.parts[0] == 'engines' and relative.parts[1] in names)


def _engine_places():
    names = _engine_names()
    found = {}
    for path in sorted(SRC.rglob('*.py')):
        relative = path.relative_to(SRC)
        if relative.parts[0] == 'engines' and not _blind_tool(relative, names):
            continue
        count = sum(value in names for value in _strings(path.read_text()))
        if count:
            found[str(relative)] = count
    return found


def _tool_places():
    names = _tool_names()
    return {str(path.relative_to(SRC)): count
            for path in sorted((SRC / 'orchestration').rglob('*.py'))
            if not path.name.startswith('tools_')
            and (count := sum(value in names for value in
                             _strings(path.read_text(), registry_calls=True)))}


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


def test_a_listed_place_that_is_clean_fails_until_its_row_is_removed():
    with pytest.raises(AssertionError):
        _assert_listed({}, {'module.py': 1})


@pytest.mark.parametrize(('source', 'expected'), [
    ('"engine_x"\nx = "engine_x"', ['engine_x']),
    ('declare(description="engine_x", requires={"engine_x"})', ['engine_x']),
    ('registry.call("operate", ctx, {"value": "operate"})', ['operate', 'value']),
    ('other.call("operate")', ['operate']),
])
def test_source_literals_exclude_only_documentation_and_registry_dispatch(source, expected):
    assert sorted(_strings(source, registry_calls=True)) == sorted(expected)
