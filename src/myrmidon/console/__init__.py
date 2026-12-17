"""Things a session can inspect and operate."""

from collections.abc import Callable

from myrmidon.console.contract import Thing
from myrmidon.core.tool import ToolContext

THINGS: dict[str, Callable[[ToolContext], Thing]] = {}
