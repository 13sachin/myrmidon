"""Check the console at the source, including registrations that no test calls."""

import ast
from dataclasses import fields
from pathlib import Path

import pytest

from myrmidon import console
from myrmidon.console.contract import Answer


@pytest.mark.parametrize(("source", "violation"), [
    ('limit = 2\nif value > limit: return Precondition(reason)', "constant criterion"),
    ('code = "BAD"\nraise ValueError(code)', "bare refusal"),
    ('limit: int = 2\nx = limit\nif value > x: return Precondition(reason)', "constant criterion"),
    ('code = "BAD"\nreason = code\nraise ValueError(reason)', "bare refusal"),
    ("Answer(d, o, s, c)", "incomplete answer"),
    ("Answer(did=d)", "incomplete answer"),
    ('raise ValueError("MISSING_INPUT")', "bare refusal"),
    ('if distance > 2:\n    return Precondition(id="DISTANCE", message=message)',
     "constant criterion"),
    ('LIMIT = 2\nif distance > LIMIT:\n    return Precondition(id="DISTANCE", message=message)',
     "constant criterion"),
    ("from myrmidon.tools.study import session_summary", "tool import"),
    ("from myrmidon import tools as t", "tool import"),
    ("from .. import tools", "tool import"),
    ("raise Refused(code)", "bare refusal"),
    ("raise MyrmidonError(code=reason)", "bare refusal"),
    ("import myrmidon.tools as t", "tool import"),
    ('Action(" ", show)', "missing description"),
    ("Action(run=show)", "missing description"),
])
def test_rejects_bad_source(tmp_path, source, violation):
    path = tmp_path / "example.py"
    path.write_text(source)
    assert list(violations(path)) == [violation]


@pytest.mark.parametrize("source", [
    "limit = 2\ndef check(limit):\n    if item > limit: return Precondition(reason)",
    "code = 'BAD'\ncode = message\nraise ValueError(code)",
    "if item is None: return Precondition(reason)",
    "if item > request.limit: return Precondition(reason)",
    "raise Refused([Precondition(id='MISSING', message=message)])",
    "Answer(d, o, state=s, cost=c, next=n)",
])
def test_accepts_valid_source(tmp_path, source):
    path = tmp_path / "example.py"
    path.write_text(source)
    assert not list(violations(path))


def test_console_sources():
    package = Path(console.__file__).parent
    assert not {p: issues for p in package.rglob("*.py") if (issues := list(violations(p)))}


def _calls(node, name):
    return isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == name


def _bound_nodes(node, names):
    """Walk in source order, carrying simple assignments within their scope."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names = names.copy()
    if isinstance(node, ast.arg):
        names.pop(node.arg, None)
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        value = _resolve(node.value, names)
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Name):
                names[target.id] = value
    yield node, names
    for child in ast.iter_child_nodes(node):
        yield from _bound_nodes(child, names)


def _resolve(node, names):
    return names.get(node.id, node) if isinstance(node, ast.Name) else node


def _constant(node):
    if isinstance(node, ast.UnaryOp):
        return _constant(node.operand)
    return (isinstance(node, ast.Constant) and node.value is not None
            or isinstance(node, ast.Name) and node.id.isupper())


def _bare(node, names):
    if not isinstance(node, ast.Call):
        return False
    if any(kw.arg == "code" for kw in node.keywords):
        return True
    for arg in node.args:
        value = _resolve(arg, names)
        if (_calls(node, "Refused") and isinstance(value, (ast.Name, ast.Constant))
                or isinstance(value, ast.Name) and value.id.isupper()
                or isinstance(value, ast.Constant) and isinstance(value.value, str)
                and value.value.isupper()):
            return True
    return False


def _fixed_test(node, names):
    return any(_constant(_resolve(value, names))
               for test in ast.walk(node.test) if isinstance(test, ast.Compare)
               for value in (test.left, *test.comparators))


def violations(path):
    tree = ast.parse(path.read_text())
    for node, names in _bound_nodes(tree, {}):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            prefix = ""
            if isinstance(node, ast.ImportFrom):
                prefix = (node.module or "") + "."
                if node.level > 1:
                    prefix = "myrmidon." + prefix.lstrip(".")
            for alias in node.names:
                if (prefix + alias.name + ".").startswith("myrmidon.tools."):
                    yield "tool import"
        if isinstance(node, ast.Raise) and node.exc and _bare(node.exc, names):
            yield "bare refusal"
        if (isinstance(node, (ast.If, ast.IfExp)) and _fixed_test(node, names)
                and any(_calls(child, "Precondition") for child in ast.walk(node))):
            yield "constant criterion"
        if _calls(node, "Answer"):
            required = [field.name for field in fields(Answer)]
            if set(required[len(node.args):]) - {kw.arg for kw in node.keywords}:
                yield "incomplete answer"
        if _calls(node, "Action"):
            description = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "description"), None)
            if description is None or isinstance(description, ast.Constant) and not (
                    isinstance(description.value, str) and description.value.strip()):
                yield "missing description"
