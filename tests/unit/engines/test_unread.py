"""Exception handlers account for unread data or explain why no data is lost."""

import ast
from pathlib import Path

SRC = Path(__file__).parents[3] / "src" / "myrmidon" / "engines"


def _unaccounted(path: Path) -> list[int]:
    text = path.read_text()
    lines = text.splitlines()
    found = []
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.ExceptHandler):
            continue
        calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
        reports = any(getattr(n.func, "attr", None) == "skip"
                      or getattr(n.func, "id", None) == "Unread" for n in calls)
        reraises = len(node.body) == 1 and isinstance(node.body[0], ast.Raise)
        reason = any("# No data lost:" in line and line.split("# No data lost:")[1].strip()
                     for line in lines[node.lineno - 1:node.end_lineno])
        if not reports and not reraises and not reason:
            found.append(node.lineno)
    return found


def test_engine_handlers_account_for_unread_data():
    missing = {str(p.relative_to(SRC)): rows for p in sorted(SRC.rglob("*.py"))
               if not p.name.startswith("tools_") and (rows := _unaccounted(p))}
    assert missing == {}
