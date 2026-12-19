"""Where a value comes from: every key an engine reads and the engine's own default for it,
the typed source of a value's authority, and the layered stores input sets and protocols
are read from.

A catalog is generated from the engine (scripts/build_key_catalog.py) and never edited.
Which keys the harness reasons about is what its stage templates set
(knowledge/methods.py `decided_keys`); every other key is the engine's default, and an input
that sets one has stepped outside what the harness reasons about.

A ``Source`` is where a value's authority comes from: a typed source someone can follow.

A layered YAML store is the shape input sets and protocols share. Three layers, read in
order and merged by id — the package's own pack (``engine``), the machine's directory beside
its config (``site``), and the project's (``project``); a later layer overrides an earlier
one. Any layer may be absent. A file that does not claim a scope is claimed by the layer it
sits in, and a file that does not parse names itself rather than vanishing. What differs
between the two stores is only the model, the directory names and which fields a search
weighs, so a subclass states those and nothing else.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from functools import cache, cached_property
from pathlib import Path
from typing import Annotated, Any, ClassVar, Generic, Literal, TypeVar

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from myrmidon.core.validation import Check, Finding
from myrmidon.text import YAML_LOADER

SourceKind = Literal[
    "doi",  # a published method — the strongest
    "url",  # a resolvable page
    "tutorial",  # a project-published worked example
    "personal_communication",  # a colleague's working setup
    "in_house",  # validated here: ledger events are the evidence
    "engine_manual",  # the engine's own documented default
    "engine_source",  # the engine's source code, read where the manual is silent
    "engine_output",  # what the engine itself wrote, recorded as a fixture
]

_DOI = re.compile(r"\b(?:doi:\s*|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/\S+)", re.I)

_URL = re.compile(r"https?://\S+")


class Source(BaseModel):
    """Where a parameter's authority comes from.

    ``kind`` matters because the bodies of material a value is distilled from carry
    different kinds of authority, and flattening them to one citation line loses exactly
    what a later reader needs in order to decide how much to trust a number.
    """

    kind: SourceKind = "doi"
    text: str  # human-readable citation line
    locator: str | None = None  # doi, url, or a path on this filesystem
    sha256: str | None = None  # the file this was distilled from
    evidence: list[str] = Field(default_factory=list)  # ledger events / workspace ids

    @model_validator(mode="after")
    def _must_resolve(self) -> Source:
        if not (self.locator or self.sha256 or self.evidence):
            raise ValueError(
                f"source {self.text[:60]!r} has no locator, sha256 or evidence — "
                "a citation nobody can follow is not a source"
            )
        return self

    @classmethod
    def from_citation(cls, citation: str) -> Source:
        """A citation string as a source. Refuses one that resolves to nothing."""
        doi = _DOI.search(citation)
        if doi:
            return cls(kind="doi", text=citation, locator=f"doi:{doi.group(1)}")
        url = _URL.search(citation)
        if url:
            return cls(kind="url", text=citation, locator=url.group(0))
        raise ValueError(
            f"citation {citation[:60]!r} carries no DOI or URL — give it a locator, "
            "or declare it as a typed source (tutorial / personal_communication / in_house)"
        )


class ValueBasis(BaseModel):
    """A value's stated reason, source index and validation scope."""

    model_config = ConfigDict(extra="forbid")

    rationale: str | None = None
    source: int | None = Field(default=None, ge=0)
    validated_on: str | None = None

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

CATALOG_DIR = Path(__file__).parent / "catalog"

def _existing_engine(name: str) -> str:
    if name not in engines():
        raise ValueError(f"no key catalog for engine {name!r}")
    return name


Engine = Annotated[str, AfterValidator(_existing_engine)]


class EngineKey(BaseModel):
    name: str  # as the engine spells it
    section: str = ""  # CPMD: the section, without the ampersand
    default: str | None = None  # the value the engine takes when the input is silent
    group: str = ""  # the heading it sits under in mdout.mdp
    unit: str = ""
    options: str = ""  # CPMD: the options the manual lists
    aliases: list[str] = Field(default_factory=list)  # CPMD: other spellings it accepts
    written: bool = True  # GROMACS: mdout.mdp writes it whatever the input says
    block: bool = False  # CPMD: it opens lines its own END line closes (END CONSTRAINTS)
    doc: str = ""
    # GROMACS: the value syntax established by the input parser or manual.
    value_kind: Literal["number", "integer", "enumeration", "text", "number_list",
                        "integer_list", "enumeration_list", "text_list",
                        "comma_number_list"] | None = None


class Catalog(BaseModel):
    engine: str
    key_syntax: Literal["sectioned", "flat"]
    version: str
    sources: list[Source]
    obsolete: list[str] = Field(default_factory=list)
    renamed: dict[str, str] = Field(default_factory=dict)
    #: CPMD: the sections whose parser was read, so a keyword of one of them the catalog
    #: lacks is one the engine does not read; a keyword of any other section is unverified
    parsed_sections: list[str] = Field(default_factory=list)
    #: how a run of this engine divides among ranks and threads (engines/<engine>/layout.py),
    #: and how a QM step's cost scales: constants of the engine, not of a machine
    decomposition: dict[str, Any] = Field(default_factory=dict)
    keys: dict[str, EngineKey]
    #: section -> (key, the words of one of its spellings), built on the first lookup
    _sections: dict[str, list[tuple[EngineKey, frozenset[str]]]] | None = PrivateAttr(
        default=None)

    @cached_property
    def _flat_keys(self) -> dict[str, EngineKey]:
        return {_mdp_match(key): entry for key, entry in self.keys.items()}

    def get(self, key: str) -> EngineKey | None:
        """The entry for a key; an indexed mdp key (``pull-coord2-k``) by its catalogued
        first index, the one the engine documents and writes (``pull-coord1-k``)."""
        if self.key_syntax != "flat":
            return self.keys.get(key.upper())
        name = _mdp_match(key)
        return self._flat_keys.get(name) or self._flat_keys.get(first_index(name))

    def is_obsolete(self, key: str) -> bool:
        """Whether grompp ignores this obsolete key."""
        if self.key_syntax != "flat":
            return key.upper() in self.obsolete
        name = _mdp_match(key)
        return any(_mdp_match(old) == name for old in self.obsolete)

    def renamed_to(self, key: str) -> str:
        """The current spelling of a renamed mdp key, or an empty string."""
        if self.key_syntax != "flat":
            return self.renamed.get(key.upper(), "")
        name = _mdp_match(key)
        return next((new for old, new in self.renamed.items() if _mdp_match(old) == name), "")

    def reads(self, key: str, *, written: bool = False, installed: str | None = None
              ) -> Literal["known", "unknown", "unverified"]:
        """What the catalog knows of a key as an input writes it: ``known`` (indexed),
        ``unknown`` (the engine's own list of what it reads has no such key: a parsed CPMD
        section's, or grompp's when the catalog was written from the ``installed`` version),
        or ``unverified`` (a section whose parser the catalog has not read, an mdp key of
        another version or of an engine whose version is unknown: the engine validates it)."""
        if self.parse(key, written=written) is not None:
            return "known"
        if self.key_syntax == "sectioned":
            if written and not key.startswith("&"):
                return "unknown"
            section = key.lstrip("&").partition("/")[0].strip().upper()
            return "unknown" if section in self.parsed_sections else "unverified"
        return "unknown" if installed == self.version else "unverified"

    def parse(self, key: str, *, written: bool = False) -> EngineKey | None:
        """Read a key's spelling; written keys must include the section marker."""
        if self.key_syntax == "sectioned":
            if written and not key.startswith("&"):
                return None
            section, _, line = key.lstrip("&").partition("/")
            return self.keyword(section, line)
        return self.get(key)

    def identity(self, key: str) -> str:
        """One name for all spellings and options of a keyword: an mdp key canonically; a
        CPMD keyword as ``SECTION/NAME`` with the required choice its options list in braces
        where the line makes one (``CPMD/NOSE IONS``, apart from ``CPMD/NOSE ELECTRONS``),
        an uncatalogued one by its own words."""
        if self.key_syntax == "flat":
            entry = self.get(key)
            if entry is None:
                return canonical(key)
            name = canonical(entry.name)
            # Indexed families share a catalog entry, but each member has its own value.
            matched = _mdp_match(key)
            if matched != _mdp_match(name):
                indices = iter(re.findall(r"\d+", matched))
                return re.sub(r"\d+", lambda _: next(indices), name)
            return name
        section, _, line = key.lstrip("&").partition("/")
        entry = self.keyword(section, line)
        if entry is None:
            return f"{section.strip().upper()}/{' '.join(line.upper().split())}"
        choice = re.match(r"\s*\{([^}]*)\}", entry.options)
        words = set(line.upper().split())
        picked = [w.strip().upper() for w in choice.group(1).split(",")] if choice else []
        made = next((w for w in picked if w in words), "")
        return f"{entry.section}/{entry.name}" + (f" {made}" if made else "")

    def indexes(self, section: str) -> bool:
        """Whether the catalog holds keywords of a CPMD section."""
        self.keyword(section, "")
        return bool(self._sections and self._sections.get(section.upper().lstrip("&")))

    def keyword(self, section: str, line: str) -> EngineKey | None:
        """The CPMD keyword a line of `section` sets, matched the way CPMD's parser
        matches: every word of the keyword (or of one of its spellings) is on the line,
        in any order. The keyword with the most words wins, so TEMPERATURE RAMP is
        TEMPERATURE and TIMESTEP IONS is TIMESTEP IONS."""
        words = set(line.upper().split())
        best, size = None, 0
        if self._sections is None:
            self._sections = {}
            for key in self.keys.values():
                spellings = self._sections.setdefault(key.section, [])
                spellings += [(key, frozenset(s.split())) for s in (key.name, *key.aliases)]
        for key, need in self._sections.get(section.upper().lstrip("&"), ()):
            if len(need) > size and need <= words:
                best, size = key, len(need)
        return best


def catalog_findings(keys: list[dict], catalog: Catalog, checks: dict[str, Check], *,
                     noun: str, unknown_means: str) -> list[Finding]:
    """Each key of an engine's input that its version's catalog does not read as written:
    one it does not have (``unknown``, which the engine's ``unknown_means`` says what it does
    with), an ``obsolete`` one, one ``renamed`` since, one no stage template or input set
    states (``out_of_scope``). ``keys`` holds each as the file writes it (``label``, ``name``,
    ``value``) with its ``status`` and, renamed, what it is now (``renamed_to``) or, out of
    scope, the engine's ``default``; ``checks`` is the engine's finding for each status."""
    engine = f"{catalog.engine.upper()} {catalog.version}"
    out = []
    for key in keys:
        check, label = checks.get(key["status"]), key["label"]
        if check is None:
            continue
        if key["status"] == "unknown":
            out.append(check.finding(f"{label}: {engine} reads no such {noun}",
                                     means=unknown_means,
                                     suggestion=f"check the spelling of {label} in the manual"))
        elif key["status"] == "unverified":
            out.append(check.finding(
                f"{label}: unverified by the {engine} catalog; validated by the engine",
                means="the catalog has not read this section's parser: the key is written as "
                "given, and the engine's own output says whether it read it",
                suggestion=f"read {label} in the engine's output after the run"))
        elif key["status"] == "obsolete":
            out.append(check.finding(f"{label}: an obsolete {noun}; {engine} ignores it",
                                     means="the value written there has no effect on the run",
                                     suggestion=f"remove {label}"))
        elif key["status"] == "renamed":
            out.append(check.finding(
                f"{label}: {engine} reads it as {key['renamed_to']}",
                means="the run takes the value under the current name; a reader of the file "
                "may not", suggestion=f"spell it {key['renamed_to']}"))
        elif key["status"] == "out_of_scope":
            default = key.get("default")
            out.append(check.finding(
                f"{label}: no stage template or input set states this {noun}"
                + (f" (the engine default is {default})" if default else ""),
                means="nothing the harness ships reasons about it, so its effect is the "
                "file's alone",
                suggestion=f"leave {key['name'] or label} at the engine default unless the "
                "study is about it"))
    return out


class SystemFact(BaseModel):
    """A key's value read from the system's own files: what decided it, from what."""

    key: str  # the engine key it decides
    value: str
    rule: str  # the function that read it
    read: list[str] = Field(default_factory=list)  # the files it read
    sha256: str = ""  # of what it read, in order
    # the value for each part a stage takes of it: a stage's restraints, by its
    # restraint key (core/simulation.py::restraint_key)
    parts: dict[str, str] = Field(default_factory=dict)
    # why a part has no value: the atoms asked that nothing holds exactly
    unmet: dict[str, str] = Field(default_factory=dict)

    @property
    def origin(self) -> str:
        return f"system:{self.rule}"


def canonical(key: str) -> str:
    """Spell a GROMACS key in lowercase with underscores for parameter dictionaries."""
    return str(key).strip().lower().replace("-", "_")


def _mdp_match(key: str) -> str:
    """GROMACS readinp.cpp uses gmx_strcasecmp_min, which ignores case, '-' and '_'."""
    return canonical(key).replace("_", "")


#: the indexed mdp option families and the index grompp numbers each
#: from: pull groups and coordinates, AWH biases and their dimensions from 1; enforced
#: rotation groups and swapped ion types from 0. The catalog holds each family's first member
#: (mdout.mdp and the manual both write it)
INDEXED = (
    (re.compile(r"^(awh)(\d+)(_?dim)(\d+)(_.+|[a-z].*)$"), 1),
    (re.compile(r"^(pull_?group|pull_?coord|awh)(\d+)(_.+|[a-z].*)$"), 1),
    (re.compile(r"^(iontype)(\d+)(_.+|[a-z].*)$"), 0),
    (re.compile(r"^(rot_?[a-z_]+?)(\d+)()$"), 0),
)


def first_index(name: str) -> str:
    """An indexed key with each family index set to its first (``awh2dim3start`` to
    ``awh1dim1start``, ``rot_k3`` to ``rot_k0``), preserving its separators."""
    for pattern, first in INDEXED:
        match = pattern.match(name)
        if match and all(int(g) >= first for g in match.groups()[1::2] if g.isdigit()):
            return "".join(str(first) if i % 2 else g for i, g in enumerate(match.groups()))
    return name


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", version)[:2]) or (0,)


def engines() -> tuple[str, ...]:
    """Engine names for which a catalog ships."""
    return tuple(sorted({p.stem.rsplit("-", 1)[0] for p in CATALOG_DIR.glob("*.yaml")}))


def shipped_versions(engine: Engine) -> list[str]:
    return sorted((p.stem[len(engine) + 1:] for p in CATALOG_DIR.glob("*.yaml")
                   if p.stem.rsplit("-", 1)[0] == engine),
                  key=_version_tuple)


def nearest_version(engine: Engine, version: str | None) -> str:
    """The shipped catalog for `version`: itself, else the newest of the same major
    release, else the newest shipped."""
    shipped = shipped_versions(engine)
    if not shipped:
        raise FileNotFoundError(f"no {engine} key catalog ships in {CATALOG_DIR}")
    if version in shipped:
        return version
    major = _version_tuple(version or "")[0]
    same = [v for v in shipped if _version_tuple(v)[0] == major]
    return (same or shipped)[-1]


@cache
def load(engine: Engine, version: str | None = None) -> Catalog:
    """The catalog nearest `version`."""
    chosen = nearest_version(engine, version)
    data = yaml.load((CATALOG_DIR / f"{engine}-{chosen}.yaml").read_text(), Loader=YAML_LOADER)
    return Catalog.model_validate(data)



def installed_version(engines: dict | None, engine: str) -> str | None:
    """The version this machine discovered of an engine; None when it has none."""
    info = (engines or {}).get(engine)
    version = getattr(info, "version", None)
    return None if version in (None, "", "unknown") else version


def for_engine(engines: dict, engine: Engine) -> Catalog:
    """The catalog for the engine this machine discovered (its version, or the nearest
    shipped)."""
    info = engines.get(engine)
    return load(engine, getattr(info, "version", None))
