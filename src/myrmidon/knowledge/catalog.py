"""Every key GROMACS and CPMD read and the engine's own default for it.

A catalog is generated from the engine (scripts/build_key_catalog.py) and never edited.
Which keys the harness reasons about is what its stage templates set
(knowledge/stage.py `decided_keys`); every other key is the engine's default, and an input
that sets one has stepped outside what the harness reasons about.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import AfterValidator, BaseModel, Field, PrivateAttr

from myrmidon.core.validation import Check, Finding
from myrmidon.knowledge.sources import Source
from myrmidon.text import YAML_LOADER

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
    doc: str = ""


class Catalog(BaseModel):
    engine: str
    key_syntax: Literal["sectioned", "flat"]
    version: str
    sources: list[Source]
    obsolete: list[str] = Field(default_factory=list)
    renamed: dict[str, str] = Field(default_factory=dict)
    #: how a run of this engine divides among ranks and threads (engines/<engine>/layout.py),
    #: and how a QM step's cost scales: constants of the engine, not of a machine
    decomposition: dict[str, Any] = Field(default_factory=dict)
    keys: dict[str, EngineKey]
    #: section -> (key, the words of one of its spellings), built on the first lookup
    _sections: dict[str, list[tuple[EngineKey, frozenset[str]]]] | None = PrivateAttr(
        default=None)

    def get(self, key: str) -> EngineKey | None:
        return self.keys.get(canonical(key) if self.key_syntax == "flat" else key.upper())

    def parse(self, key: str, *, written: bool = False) -> EngineKey | None:
        """Read a key's spelling; written keys must include the section marker."""
        if self.key_syntax == "sectioned":
            if written and not key.startswith("&"):
                return None
            section, _, line = key.lstrip("&").partition("/")
            return self.keyword(section, line)
        return self.get(key)

    def identity(self, key: str) -> str:
        """One name for all spellings and options of a keyword."""
        if self.key_syntax == "flat":
            return canonical(key)
        entry = self.parse(key)
        return f"{entry.section}/{entry.name}" if entry is not None else key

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
    # restraint key (core/mandate.restraint_key)
    parts: dict[str, str] = Field(default_factory=dict)
    # why a part has no value: the atoms asked that nothing holds exactly
    unmet: dict[str, str] = Field(default_factory=dict)

    @property
    def origin(self) -> str:
        return f"system:{self.rule}"


def canonical(key: str) -> str:
    """One spelling of a GROMACS key: grompp treats '-' and '_' alike, and case too."""
    return str(key).strip().lower().replace("-", "_")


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



def for_engine(engines: dict, engine: Engine) -> Catalog:
    """The catalog for the engine this machine discovered (its version, or the nearest
    shipped)."""
    info = engines.get(engine)
    return load(engine, getattr(info, "version", None))
