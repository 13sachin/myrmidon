"""Small text helpers every part of the harness uses."""

from __future__ import annotations

import yaml

#: libyaml's safe loader where PyYAML was built with it: the same documents, read ten times
#: faster than the pure-Python one (a study reads its mandate and the knowledge pack on most
#: calls)
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

#: how much of a failed run's log travels with its observation and its question: enough
#: for the error and the steps before it, read by the model or the researcher
LOG_TAIL_LINES = 80


def tail(text: str, n_lines: int = 30) -> str:
    """The last ``n_lines`` lines of ``text``: what a failure shows of a log."""
    return "\n".join(text.splitlines()[-n_lines:])


#: Maximum engine error excerpt and the tail retained from each diagnostic stream.
ERROR_CHARS = 1200
ERROR_TAIL_LINES = 20


def cut_at_line(text: str, limit: int = ERROR_CHARS) -> str:
    """Cut text to at most the character limit at a line end."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    return head[:head.rfind("\n")] if "\n" in head else head
