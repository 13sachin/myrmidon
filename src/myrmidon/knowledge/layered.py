"""A layered YAML store: the shape input sets and protocols share.

Three layers, read in order and merged by id — the package's own pack (``engine``), the
machine's directory beside its config (``site``), and the project's (``project``); a later
layer overrides an earlier one. Any layer may be absent. A file that does not claim a scope
is claimed by the layer it sits in, and a file that does not parse names itself rather than
vanishing. What differs between the two stores is only the model, the directory names and
which fields a search weighs, so a subclass states those and nothing else.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Generic, Literal, TypeVar

import yaml
from pydantic import BaseModel

from myrmidon.text import YAML_LOADER

Scope = Literal["engine", "site", "project"]

T = TypeVar("T", bound=BaseModel)


#: (model, path, layer) -> (mtime_ns, size, the validated item). A study reads the store
#: hundreds of times per tool call; validating every file on each read dominates the call.
#: The caller gets a copy, so an item it changes never reaches the next caller.
_ITEMS: dict[tuple[type, Path, str], tuple[int, int, BaseModel]] = {}

#: the package this module ships in. The pack it holds does not change under a running
#: process, so each of its directories is listed and read once; a site or project layer is
#: checked for edits on every read.
PACKAGE = Path(__file__).resolve().parents[1]
#: (model, directory, layer) -> the items of a directory inside :data:`PACKAGE`
_SHIPPED: dict[tuple[type, Path, str], list] = {}


class LayeredStore(Generic[T]):
    model: ClassVar[type[BaseModel]]
    kind: ClassVar[str]  # how a missing id is named: "no inputset 'x'"
    dirname: ClassVar[str]  # of the package pack, the site directory and the project's
    #: a query with no usable term lists everything (protocols) or nothing (input sets)
    empty_query_lists_all: ClassVar[bool] = False

    def __init__(self, path: Path | None = None, site_path: Path | None = None,
                 builtin_path: Path | None = None):
        self.builtin_path = Path(builtin_path) if builtin_path else self.builtin_dir()
        self.site_path = Path(site_path).expanduser() if site_path else None
        self.path = Path(path) if path else None

    @classmethod
    def builtin_dir(cls) -> Path:
        return Path(__file__).parent / cls.dirname

    @classmethod
    def site_dir(cls) -> Path:
        return Path("~/.config/myrmidon") / cls.dirname

    @classmethod
    def default(cls, project_dir: Path | None = None):
        """The package's pack, the site directory next to the machine config, and the
        store's directory in the project (cwd)."""
        root = Path(project_dir or Path.cwd())
        return cls(path=root / cls.dirname, site_path=cls.site_dir())

    @classmethod
    def with_layers(cls, layers: list[Scope], project_dir: Path | None = None):
        """:meth:`default` reduced to the layers named; the package's pack is always read."""
        root = Path(project_dir or Path.cwd())
        return cls(path=root / cls.dirname if "project" in layers else None,
                   site_path=cls.site_dir() if "site" in layers else None)

    @classmethod
    def builtin(cls):
        """Only the pack shipped in the package — no site or project layer."""
        return cls()

    @property
    def layers(self) -> list[tuple[Scope, Path]]:
        out: list[tuple[Scope, Path]] = [("engine", self.builtin_path)]
        if self.site_path is not None:
            out.append(("site", self.site_path))
        if self.path is not None:
            out.append(("project", self.path))
        return out

    def _read(self, directory: Path, layer: Scope) -> list[T]:
        key = (self.model, directory, layer)
        if key in _SHIPPED:
            return _SHIPPED[key]
        if not directory.is_dir():
            return []
        items = [self._item(path, layer) for path in sorted(directory.glob("*.yaml"))]
        if directory.resolve().is_relative_to(PACKAGE):
            _SHIPPED[key] = items
        return items

    def _item(self, path: Path, layer: Scope) -> T:
        """The validated item a file holds, shared with every other reader: a public method
        hands out a copy of it, never the item itself."""
        st = path.stat()
        key = (self.model, path, layer)
        hit = _ITEMS.get(key)
        if hit is None or hit[:2] != (st.st_mtime_ns, st.st_size):
            try:
                item = self.model.model_validate(yaml.load(path.read_text(), Loader=YAML_LOADER))
            except Exception as exc:  # a broken file must name itself, not vanish
                raise ValueError(f"{path}: {exc}") from exc
            item.layer = layer
            if "sha256" in type(item).model_fields:
                item.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            if "scope" not in item.model_fields_set:
                item.scope = layer
            hit = (st.st_mtime_ns, st.st_size, item)
            _ITEMS[key] = hit
        return hit[2]

    def _merged(self) -> list[T]:
        merged: dict[str, T] = {}
        for layer, directory in self.layers:
            for item in self._read(directory, layer):
                merged[item.id] = item
        return list(merged.values())

    def all(self) -> list[T]:
        """Every item from every layer; later layers override earlier ones by id."""
        return self.matching(lambda item: True)

    def matching(self, keep: Callable[[T], bool]) -> list[T]:
        """:meth:`all` reduced to the items ``keep`` accepts."""
        return [item.model_copy(deep=True) for item in self._merged() if keep(item)]

    def by_layer(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self._merged():
            key = item.layer or "project"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def get(self, item_id: str) -> T:
        clean = item_id.removeprefix(f"{self.kind}:").partition("@")[0]
        items = self._merged()
        found = next((item for item in items if item.id == clean), None)
        # an id it was published under before: a study that cited it still resolves, and
        # its version check says whether the values are the ones it was written against
        found = found or next((item for item in items if clean in getattr(item, "aliases", ())),
                              None)
        if found is not None:
            return found.model_copy(deep=True)
        raise KeyError(f"no {self.kind} {item_id!r}")

    def get_versioned(self, ref: str) -> tuple[T, str | None]:
        """Resolve ``<kind>:<id>@v<N>``, ``<id>@v<N>``, or ``<id>`` to ``(item, wanted)``."""
        clean = ref.removeprefix(f"{self.kind}:")
        item_id, sep, ver = clean.partition("@")
        wanted = ver.removeprefix("v") if sep else None
        return self.get(item_id), wanted

    # what an item IS outweighs what it mentions
    def primary_text(self, item: T) -> str:
        return f"{item.id} {item.title}"

    def prose_text(self, item: T) -> str:
        return f"{item.applicability} {getattr(item, 'system_class', '')} {item.notes}"

    def search(self, query: str) -> list[T]:
        terms = {t for t in query.lower().split() if len(t) > 2}
        scored = []
        for item in self._merged():
            primary, prose = self.primary_text(item).lower(), self.prose_text(item).lower()
            score = (sum(2 for t in terms if t in primary)
                     + sum(1 for t in terms if t in prose))
            if score or (self.empty_query_lists_all and not terms):
                scored.append((score, item))
        scored.sort(key=lambda pair: -pair[0])
        return [item.model_copy(deep=True) for _, item in scored]
