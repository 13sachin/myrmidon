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
