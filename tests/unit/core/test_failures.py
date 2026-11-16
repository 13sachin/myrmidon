"""Every failure the source constructs states a code: read from the source, never run. A
call that waits on the researcher is no failure and states its question in place of a code
(``failure=WAITING``)."""

import ast
from pathlib import Path

SRC = Path(__file__).parents[3] / "src" / "myrmidon"


def _uncoded(path: Path) -> list[int]:
    """The lines of ``path`` that build an ``Observation(ok=False, ...)`` with no ``error``."""
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", getattr(node.func, "attr", None))
        kw = {k.arg: k.value for k in node.keywords}
        ok = kw.get("ok")
        waits = getattr(kw.get("failure"), "id", None) == "WAITING"
        if (name == "Observation" and isinstance(ok, ast.Constant) and ok.value is False
                and "error" not in kw and not waits):
            out.append(node.lineno)
    return out


def test_no_failure_in_the_source_is_built_without_a_code():
    uncoded = {str(p.relative_to(SRC)): lines for p in sorted(SRC.rglob("*.py"))
               if (lines := _uncoded(p))}
    assert uncoded == {}
