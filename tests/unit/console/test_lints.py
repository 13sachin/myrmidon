"""Check the console at the source, including registrations that no test calls."""

import ast
from pathlib import Path

import pytest

from myrmidon import console


@pytest.mark.parametrize(("source", "violation"), [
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


def test_console_sources():
    package = Path(console.__file__).parent
    assert not {p: issues for p in package.rglob("*.py") if (issues := list(violations(p)))}


def _calls(node, name):
    return isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == name


def _constant(node):
    return isinstance(node, ast.Constant) or isinstance(node, ast.Name) and node.id.isupper()


def _bare(node):
    return any(isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isupper()
               or isinstance(n, ast.Name) and n.id.isupper()
               or isinstance(n, ast.keyword) and n.arg == "code" or _calls(n, "Refused")
               for n in ast.walk(node))


def _fixed_test(node):
    return any(isinstance(test, ast.Compare) and any(map(_constant, ast.iter_child_nodes(test)))
               for test in ast.walk(node.test))


def violations(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            prefix = ""
            if isinstance(node, ast.ImportFrom):
                prefix = (node.module or "") + "."
                if node.level > 1:
                    prefix = "myrmidon." + prefix.lstrip(".")
            for alias in node.names:
                if (prefix + alias.name + ".").startswith("myrmidon.tools."):
                    yield "tool import"
        if isinstance(node, ast.Raise) and node.exc and _bare(node.exc):
            yield "bare refusal"
        if (isinstance(node, (ast.If, ast.IfExp)) and _fixed_test(node)
                and any(_calls(child, "Precondition") for child in ast.walk(node))):
            yield "constant criterion"
        if _calls(node, "Action"):
            description = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "description"), None)
            if description is None or isinstance(description, ast.Constant) and not (
                    isinstance(description.value, str) and description.value.strip()):
                yield "missing description"
