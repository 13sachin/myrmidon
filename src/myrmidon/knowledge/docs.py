"""What the agent can read when it is not sure: the documentation corpus and its search, and
the shipped skills.

The corpus holds engine documentation, CLI tool reference, CPMD keywords and selection
grammars, built by `scripts/build_docs_corpus.py` and read here.

Every passage is a verbatim or catalog-derived excerpt with the page it came from, the
section, the engine version it documents and the page's sha256, so a citation the agent
gives is checkable and a value it quotes is one a tool returned. The corpus is filtered by
the versions `doctor` found: an option whose default changed between versions must never
come back from the wrong one.

Search combines BM25 term weighting with field boosts and engine-catalog alias/rename
expansion: an exact hit on the option, keyword, or tool name asked about outranks prose,
and catalog aliases (`vdwtype` -> `vdw-type`, `nstxtcout` -> `nstxout-compressed`,
`ANNEAL` -> `ANNEALING`) expand automatically.

A query is built from an engine version and a question. The skills are read here too: their
properties, how they are found, and the native loop's opening turn that offers them.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import Observation, SkillHit, failed
from myrmidon.core.study_spec import workflows
from myrmidon.core.tool import Refused, ToolContext, recorded
from myrmidon.core.validation import Precondition
from myrmidon.knowledge import workflow_knowledge_files
from myrmidon.text import YAML_LOADER

_STOPWORDS = frozenset(
    ["the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is",
     "are", "was", "were", "be", "been", "at", "by", "from", "this", "that"]
)


def _tokens(text: str) -> set[str]:
    raw = {
        t
        for t in re.findall(r"[a-z0-9_.-]+", text.lower())
        if len(t) > 1 and t not in _STOPWORDS
    }
    expanded = set(raw)
    for t in raw:
        if "-" in t or "_" in t:
            expanded.add(t.replace("_", "-"))
            expanded.add(t.replace("-", "_"))
            expanded.add(t.replace("-", "").replace("_", ""))
            for part in re.split(r"[-_]+", t):
                if len(part) > 2 and part not in _STOPWORDS:
                    expanded.add(part)
    return expanded


@cache
def _catalog_aliases() -> dict[str, set[str]]:
    """Map stripped/aliased option names to their canonical dashed/underscored tokens."""
    from myrmidon.knowledge.catalog import engines, load, shipped_versions

    aliases: dict[str, set[str]] = {}
    for engine in engines():
        for ver in shipped_versions(engine):
            cat = load(engine, ver)
            for _key, entry in cat.keys.items():
                canon = entry.name.lower().replace("_", "-")
                bare = canon.replace("-", "").replace(" ", "")
                forms = {canon, canon.replace("-", "_"), entry.name.lower()}
                for al in entry.aliases:
                    forms.add(al.lower())
                aliases.setdefault(bare, set()).update(forms)
                for f in list(forms):
                    aliases.setdefault(f, set()).update(forms)
            for old, new in cat.renamed.items():
                old_c = old.lower().replace("_", "-")
                new_c = new.lower().replace("_", "-")
                aliases.setdefault(old_c, set()).update({new_c, new_c.replace("-", "_")})
                aliases.setdefault(old.lower(), set()).update({new_c, new_c.replace("-", "_")})
    return aliases


def _expand_query(tokens: set[str]) -> set[str]:
    amap = _catalog_aliases()
    out = set(tokens)
    for t in list(tokens):
        if len(t) <= 3:
            continue
        if t in amap:
            out.update(_tokens(" ".join(amap[t])))
        bare = t.replace("-", "").replace("_", "")
        if len(bare) > 3 and bare in amap:
            out.update(_tokens(" ".join(amap[bare])))
    return out


BUILTIN_DOCS = Path(__file__).parent / "docs"


class DocumentationSource(BaseModel):
    """Whether a source needs an installed release before an unrestricted search uses it."""

    follows_installed: bool = True


def documentation_sources() -> dict[str, DocumentationSource]:
    """The listed documentation sources and their version-selection policy."""
    data = yaml.load((BUILTIN_DOCS / "sources.yaml").read_text(), Loader=YAML_LOADER)
    return {name: DocumentationSource.model_validate(spec) for name, spec in data.items()}


class Passage(BaseModel):
    source: str  # the name in sources.yaml
    version: str
    page: str
    section: str
    text: str  # verbatim excerpt; empty when the licence allows pointers only
    locator: str  # URL with fragment, the citation
    sha256: str = ""
    licence: str = ""

    def citation(self) -> str:
        return f"{self.source} {self.version}, {self.section} — {self.locator}"


def _major(version: str) -> str:
    """'2021.6' -> '2021'; 'unknown' -> ''. Documentation is per release series."""
    m = re.match(r"(\d{4}|\d+)", version or "")
    return m.group(1) if m else ""


class DocStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else BUILTIN_DOCS
        self._passages: list[Passage] | None = None
        self._df: dict[str, int] | None = None
        self._avg_len: float = 100.0

    def all(self) -> list[Passage]:
        if self._passages is None:
            found: list[Passage] = []
            if self.path.is_dir():
                for file in sorted(self.path.glob("*.jsonl")):
                    for line in file.read_text().splitlines():
                        if line.strip():
                            found.append(Passage.model_validate(json.loads(line)))
            self._passages = found
            df: dict[str, int] = {}
            total_len = 0
            for p in found:
                toks = _tokens(p.section) | _tokens(p.text)
                total_len += max(len(toks), 1)
                for t in toks:
                    df[t] = df.get(t, 0) + 1
            self._df = df
            self._avg_len = (total_len / len(found)) if found else 100.0
        return self._passages

    def versions(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for p in self.all():
            out.setdefault(p.source, set()).add(p.version)
        return out

    def series_for(self, installed: dict[str, str] | None) -> dict[str, tuple[str, str]]:
        """For every documented source: the installed version and the documented release
        series the search will use — the installed one when the corpus has it, else the
        nearest. An engine newer than the corpus gets the newest documentation there is,
        and the caller says so; refusing would leave the agent with nothing."""
        out: dict[str, tuple[str, str]] = {}
        sources = documentation_sources()
        for source, versions in self.versions().items():
            have = (installed or {}).get(source)
            if have is None:
                policy = sources.get(source)
                if policy is not None and not policy.follows_installed:
                    newest = sorted(versions)[-1]
                    out[source] = (newest, _major(newest))
                continue
            majors = {_major(v) for v in versions if _major(v)}
            want = _major(have)
            if not want or want in majors or not majors:
                out[source] = (have, want)
            else:
                nearest = min(majors, key=lambda m: abs(int(m) - int(want)))
                out[source] = (have, nearest)
        return out

    def search(self, query: str, *, limit: int = 3, source: str | None = None,
               installed: dict[str, str] | None = None) -> list[Passage]:
        """The best passages for a question using BM25 + section/option exact-match boosts."""
        raw_probe = _tokens(query)
        if not raw_probe:
            return []
        probe = _expand_query(raw_probe)
        raw_names = {t.replace("_", "-") for t in raw_probe}
        raw_bare = {t.replace("-", "").replace("_", "") for t in raw_probe if len(t) > 3}
        exp_names = {t.replace("_", "-") for t in probe}
        exp_bare = {t.replace("-", "").replace("_", "") for t in probe if len(t) > 3}

        passages = self.all()
        n_docs = max(len(passages), 1)
        df = self._df or {}
        avgdl = self._avg_len

        series = self.series_for(installed) if installed is not None else {}
        scored: list[tuple[float, Passage]] = []
        for p in passages:
            if source and p.source != source:
                continue
            if installed is not None and not source:
                if p.source not in series:
                    continue
                _, use = series[p.source]
                if use and _major(p.version) and _major(p.version) != use:
                    continue
            section_tokens = _tokens(p.section)
            body_tokens = _tokens(p.text)
            matched = probe & (section_tokens | body_tokens)
            if not matched:
                continue

            dl = max(len(body_tokens), 1)
            score = float(len(raw_probe & body_tokens))
            for t in matched:
                doc_freq = df.get(t, 1)
                idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                tf = (1 if t in body_tokens else 0) + (2 if t in section_tokens else 0)
                bm25 = idf * (tf * 2.2) / (tf + 1.2 * (0.15 + 0.85 * min(dl / avgdl, 1.5)))
                weight = 0.5 if t in raw_probe else 0.25
                score += weight * bm25

            section_clean = (
                p.section.removeprefix("mdp option ")
                .removeprefix("gmx ")
                .removeprefix("CPMD &")
                .replace("_", "-")
                .lower()
            )
            section_leaf = section_clean.split("/")[-1]
            section_bare = section_leaf.replace("-", "").replace(" ", "")
            if (section_clean in raw_names or section_leaf in raw_names
                    or (section_bare and section_bare in raw_bare)):
                score += 100.0  # the option, tool, or keyword asked about directly
            elif (section_clean in exp_names or section_leaf in exp_names
                    or (section_bare and section_bare in exp_bare)):
                score += 60.0  # matched via catalog alias/rename
            # a section title is strong evidence only when it accounts for most of what
            # was asked, so the boost scales with the share of the question it covers: a
            # title holding one word of a long question says far less about the passage
            # than the body of the option that answers it
            elif raw_probe & section_tokens:
                hits = len(raw_probe & section_tokens)
                score += 15.0 * hits * hits / len(raw_probe)
            elif probe & section_tokens:
                hits = len(probe & section_tokens)
                score += 6.0 * hits * hits / len(probe)
            if score > 0:
                scored.append((score, p))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [p for _, p in scored[:limit]]


def excerpt(text: str, query: str, width: int = 700) -> str:
    """The part of a long passage nearest the query's words, so three passages stay
    under the token cap a tool answer allows."""
    if len(text) <= width:
        return text
    probe = _expand_query(_tokens(query))
    words = text.split()
    best, best_at = -1, 0
    for i in range(0, len(words), 20):
        window = " ".join(words[i:i + 120]).lower()
        hits = sum(1 for t in probe if t in window)
        if hits > best:
            best, best_at = hits, i
    piece = " ".join(words[best_at:best_at + 120])
    return ("… " if best_at else "") + piece + (" …" if best_at + 120 < len(words) else "")

# --- skills: the worked recipes, for every driver rather than two ---------------------



def skills_dir() -> Path:
    """The skills this install ships (packaged with the module, like the input sets)."""
    return Path(__file__).resolve().parent / "skills"


def study_skills() -> list[Path]:
    """Each shipped study skill's SKILL.md, in name order; a directory named with a leading
    underscore (the shared topics) is not a skill."""
    found = workflow_knowledge_files("skills", "*/SKILL.md") + sorted(
        skills_dir().glob("*/SKILL.md"))
    by_name = {p.parent.name: p for p in reversed(found)
               if p.is_file() and not p.parent.name.startswith("_")}
    return [by_name[name] for name in sorted(by_name)]


def topics() -> dict[str, Path]:
    """Each topic by name: those the workflow packages ship (``<package>/topics/<name>.md``),
    then the shared craft topics (``skills/_topics/<name>.md``)."""
    found = workflow_knowledge_files("topics", "*.md") + sorted(
        (skills_dir() / "_topics").glob("*.md"))
    return dict(sorted({p.stem: p for p in reversed(found)}.items()))


_FRONT_MATTER = re.compile(r"---\n(.*?)\n---\n", re.S)


def read_skill_properties(skill_md: Path) -> dict[str, str]:
    """Read the fields shared by the page index and the skill contract.

    Use the Agent Skills parser for SKILL.md when installed. Topics and installations
    without skills-ref read the same YAML metadata directly.
    """
    try:
        import skills_ref
    except ImportError:
        skills_ref = None
    skill = skill_md.name == "SKILL.md"
    if skill and skills_ref is not None:
        fields = skills_ref.read_properties(skill_md.parent).to_dict()
    else:
        head = _FRONT_MATTER.match(skill_md.read_text())
        fields = yaml.load(head[1], Loader=YAML_LOADER) if head else {}
    metadata = fields.get("metadata", {})
    return {
        "name": fields.get("name", skill_md.parent.name if skill else skill_md.stem),
        "description": fields.get("description", ""),
        "license": fields.get("license") or "",
        "compatibility": fields.get("compatibility") or "",
        **{key: metadata.get(f"myrmidon-{key}", "") for key in
           ("question", "tools", "protocols", "stages", "kind", "uses", "study")},
    }


def _page_text(path: Path) -> str:
    """Keep offsets in the published text. Skills include their Agent Skills header,
    topics start at the title, and neither read includes the index fields."""
    text = path.read_text()
    head = _FRONT_MATTER.match(text)
    if not head:
        return text
    header = ""
    if path.name == "SKILL.md":
        header = re.sub(r"^  myrmidon-(?:kind|uses|study):.*\n", "", head[0], flags=re.M)
    return header + text[head.end():]


def _page_index(pages: dict[str, dict[str, str]]) -> str:
    groups: dict[str, list[str]] = {}
    for name, props in pages.items():
        row = f"- {name} — {props['question']}"
        if props["uses"]:
            row += " | uses " + ", ".join(props["uses"].split())
        if props["study"]:
            row += " | study " + props["study"]
        groups.setdefault(props["kind"], []).append(row)
    return "\n\n".join(f"## {kind.title()}\n" + "\n".join(groups[kind])
                       for kind in ("task", "method", "study", "booking") if kind in groups)


def skill_hit(name: str, props: dict[str, str]) -> SkillHit:
    return SkillHit(
        name=name,
        description=props["description"],
        question=props["question"],
    )


def skill_catalogue() -> list[tuple[str, str]]:
    """(name, description) of every shipped skill, in name order: what a model chooses from."""

    return [(path.parent.name, " ".join(read_skill_properties(path).get("description", "").split()))
            for path in study_skills()]


def skill_opening(given: Sequence[str] | None = None) -> dict | None:
    """The tool a native session's first turn must call: `skill_lookup`, with the skills as
    a closed choice and each one's "use when" in front of the model.

    Smaller models do not call `skill_lookup` on their own, and a study driven without its
    skill fails the checks the skill names. The choice stays the model's; the runtime only
    makes choosing the first step. ``given`` are the skills the session's role is given,
    where its settings list them. None when there is none to choose."""
    skills = [s for s in skill_catalogue() if given is None or s[0] in given]
    if not skills:
        return None
    menu = "\n".join(f"- {name}: {description}" for name, description in skills)
    return {"type": "function", "function": {
        "name": "skill_lookup",
        "description": "Before anything else, choose the skill for this request and read it: "
                       "how a request of this kind becomes a mandate, and what decides each "
                       "step. Pick the one whose 'use when' fits best:\n" + menu,
        "parameters": {"type": "object", "properties": {
            "skill": {"type": "string", "enum": [name for name, _ in skills]}},
            "required": ["skill"]},
    }}


def release_series(version: str) -> str:
    return _major(version)


def params_query(query: str) -> str:
    return repr(query if len(query) <= 60 else query[:57] + "…")


# --- the skills and the documentation, read by a call ---------------------------------


#: the most of a text one result carries: the agent loop sends a result whole up to a budget
#: of its own, which holds a part of this size beside the listing it comes with; a result
#: over that budget is abbreviated, and the part would reach the model cut
PART_CHARS = 6500

#: words a model looks shared guidance up by, and the topic that holds it
ALIASES = {
    "harness": "how-the-harness-works", "orientation": "how-the-harness-works",
}


def skill_aliases() -> dict[str, str]:
    """The names a lead may use for shared or workflow guidance."""
    aliases = ALIASES.copy()
    for held in workflows():
        if held.knowledge is not None:
            for name, target in held.knowledge.aliases.items():
                aliases.setdefault(name, target)
    return aliases


class SkillLookupRequest(BaseModel):
    skill: str = Field(
        default="",
        description="the skill to read in full (a topic's name is read as the topic). Empty "
        "lists the skills and the topics, with what each skill is for.",
    )
    topic: str = Field(default="", description="a shared craft topic a skill names, read in "
                       "full in place of the skill (a skill's name is read as the skill)")
    offset: int = Field(default=0, ge=0, description="where in the text to read from, for "
                        "one that is longer than a result carries; the result says where "
                        "the next part starts")
    max_chars: int = Field(default=PART_CHARS, ge=1, le=PART_CHARS,
                           description="the most of the text to return")


def _resolved(name: str, skills: dict[str, Path], shared: dict[str, Path]
              ) -> tuple[str, str, Path] | None:
    """(``skill`` or ``topic``, its name, its file) for a name given as either, spelled
    with spaces or underscores or by a registered alias."""
    key = "-".join(name.lower().replace("_", " ").split())
    key = skill_aliases().get(key, key)
    for kind, table in (("skill", skills), ("topic", shared)):
        if key in table:
            return kind, key, table[key]
    return None


@recorded("skill_lookup", navigation=True, needs_workspace=False)
def lookup_skill(ctx: ToolContext, params: SkillLookupRequest) -> Observation:
    """Skills reach every driver through a tool, not through a client's private directory.

    `init-project` copies these into `.claude/skills/` and `.qwen/skills/`, which reaches
    only the clients that read those directories and neither agent loop. A session that
    cannot read the recipe for the pipeline it is running is the same failure as a hidden
    tool.

    A skill holds the scientific procedure to build, adapt and judge a study's protocol
    across biochemical contexts. Numerical constants live in methods and input sets, and
    published starting sequences live in protocol templates, which is why the description
    above promises neither.
    """
    root = ctx.workspace.root if ctx.workspace else None
    shared = topics()
    shipped = {path.parent.name: path for path in study_skills()}
    skills = {name: path for name, path in shipped.items()
              if ctx.skills is None or name in ctx.skills}
    named = params.topic or params.skill

    if named:
        hit = _resolved(named, shipped, shared)
        if hit is not None and hit[0] == "skill" and hit[1] not in skills:
            raise Refused([Precondition(
                id="SKILL_OUTSIDE_ROLE",
                message=f"the skill {hit[1]} is not among those this role is given",
                suggestion="read one of " + ", ".join([*skills, *shared]))])
        if hit is None:
            return failed(
                "SKILL_TOPIC_UNKNOWN" if params.topic else "SKILL_UNKNOWN",
                f"no skill or topic {named!r}; skills: {', '.join(skills) or 'none'}"
                f"; topics: {', '.join(shared) or 'none'}",
                "set skill or topic to one of these, or leave both empty to list them")
        kind, name, path = hit
        ref = ArtifactRef.from_path(path, "skill", root)
        text = _page_text(path)
        part = text[params.offset:params.offset + params.max_chars]
        end = params.offset + len(part)
        more = (f"; characters {params.offset}-{end} of {len(text)}: read on with "
                f"offset={end}" if end < len(text) else "")
        # hashed into the event's inputs: the ledger says which text the study read
        if kind == "skill":
            props = read_skill_properties(path)
            extra = {"skill_id": name, "skills": [skill_hit(name, props)], "topics": list(shared)}
            said = f"{name}: {props['description'][:160]}"
        else:
            extra = {"topic": name}
            said = f"topic {name}"
        said += f" (read as {named!r})" if name != named else ""
        return Observation(ok=True, summary=said + more, content=part, sha256=ref.sha256,
                           inputs=[ref], offset=params.offset,
                           next_offset=end if end < len(text) else None,
                           total_chars=len(text), **extra)

    pages = {name: read_skill_properties(path) for name, path in (skills | shared).items()}
    index = _page_index(pages)
    return Observation(
        ok=True,
        summary='Read a page with skill_lookup(skill="<name>") or skill_lookup(topic="<name>").',
        content=index, total_chars=len(index), next_offset=None,
        skills=[skill_hit(name, pages[name]) for name in skills],
        topics=list(shared),
    )


class KnowledgeOption(BaseModel):
    """One route the agent can put to the user: what it is, where it comes from."""
    title: str
    how: str  # one or two sentences, assembled from the sources named in `cites`
    kind: str  # "inputset" (an input set sets it) | "documented" (the manual's)
    cites: list[str] = Field(default_factory=list)
    inputset: str | None = None  # inputset id, for kind inputset
    value: str | None = None  # what that inputset sets


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(description="the question or the option name, e.g. 'refcoord-scaling "
                       "with position restraints under pressure coupling' or 'tcoupl'")
    mode: str = Field(default="passages", pattern="^(passages|options)$",
                      description="passages: cited excerpts of the documentation. options: "
                      "two or three routes for a decision, assembled from what an input set "
                      "sets and what the documentation offers — to "
                      "put to the user as named, cited alternatives")
    source: str | None = Field(default=None,
                               description="restrict to one engine's documentation; default: "
                               "the engines this machine has, at their installed versions")
    max_results: int = Field(default=3, ge=1, le=5)

    @field_validator("source")
    @classmethod
    def _listed_source(cls, value: str | None) -> str | None:
        if value is not None:
            sources = documentation_sources()
            if value not in sources:
                raise ValueError(f"unknown documentation source {value!r}; choose from "
                                 + ", ".join(sources))
        return value


@recorded("knowledge_search", navigation=True, needs_workspace=False)
def search_knowledge(ctx: ToolContext, params: KnowledgeSearchRequest) -> Observation:
    """Verbatim, cited passages of the installed engines' documentation for an option,
    keyword or method, at the installed versions; or, in ``options`` mode, the routes for a
    decision an input set, a stage template and the documentation offer."""
    store = _store(ctx)
    installed = {name: info.version for name, info in ctx.engines.items()
                 if getattr(info, "available", False)}
    found = store.search(params.query, limit=params.max_results, source=params.source,
                         installed=installed)
    if not found:
        known = ", ".join(f"{s} {'/'.join(sorted(v))}" for s, v in store.versions().items())
        return failed(
            "KNOWLEDGE_NOT_DOCUMENTED",
            f"nothing documented for {params.query!r} in the corpus "
            f"({known or 'empty'}); say so rather than guessing, or ask the user",
            "set query to the option or keyword as the manual spells it"
            + (", or leave source unset" if params.source else ""),
            versions=installed)
    shown = [p.model_copy(update={"text": excerpt(p.text, params.query)}) for p in found]
    if params.mode == "options":
        return _options(ctx, params.query, shown, installed, store)
    # an engine newer than the corpus reads the nearest documentation, and is told so:
    # a default may have changed between the two, and the citation names the series read
    mismatch = [f"{src}: installed {have}, documentation read is the {use} series"
                for src, (have, use) in store.series_for(installed).items()
                if use and have and use != release_series(have)
                and any(p.source == src for p in shown)]
    return Observation(
        ok=True,
        # the passages are in `passages` and their quotable lines in `citations`: the summary
        # only counts them, so no excerpt is carried three times
        summary=f"{len(shown)} passage(s) for {params.query!r}; quote a passage by its "
                "line in citations"
                + ("\nNote — " + "; ".join(mismatch) + ". Check the option in the installed "
                   "version's own manual before relying on a default." if mismatch else ""),
        passages=shown, citations=[p.citation() for p in shown], versions=installed)


_STORE: DocStore | None = None


def _store(ctx: ToolContext) -> DocStore:
    """One store per process: the corpus is read once and is the same for every call."""
    global _STORE
    if _STORE is None:
        _STORE = DocStore()
    return _STORE


def _options(ctx: ToolContext, query: str, passages: list[Passage], installed: dict,
             store: DocStore) -> Observation:
    """Routes for a decision, from the stage templates, any input sets and the
    documentation. Nothing here is ranked or recommended: a template's or set's setting is
    one route, the documentation's alternatives another — the user chooses."""
    from myrmidon.knowledge.inputsets import InputSetStore

    options: list[KnowledgeOption] = []
    # the option the question is about: the best passage's, when it is an mdp option
    primary = (passages[0].section.replace("mdp option ", "")
               if passages and passages[0].section.startswith("mdp option ") else None)
    inputsets = ctx.inputsets if ctx.inputsets is not None else InputSetStore.default()
    if primary:
        want = primary.replace("-", "_")
        for inputset in inputsets.all():
            spec = next(
                (s for k, s in inputset.parameters.items() if k.replace("-", "_") == want),
                None,
            )
            if spec is None:
                continue
            src = (inputset.sources[spec.source].text if spec.source is not None
                   and spec.source < len(inputset.sources) else None)
            options.append(KnowledgeOption(
                title=f"{primary} = {spec.value} — what inputset {inputset.id} does",
                how=spec.rationale or f"The inputset sets {primary} = {spec.value}.",
                kind="inputset", inputset=inputset.id,
                value=str(spec.value), cites=[c for c in [src] if c]))
        # what a stage template does with it: a value, or one per state the stage chooses
        from myrmidon.knowledge.methods import MethodStore, TemplateStore, flattened

        templates, methods = TemplateStore.default(), MethodStore.default()
        for template in templates.all():
            if not template.kinds:
                continue
            forms, sources = flattened(template, templates)
            form = next((f for k, f in forms.items() if k.replace("-", "_") == want), None)
            if form is None:
                continue
            src = (sources[form.source].text if form.source is not None
                   and form.source < len(sources) else None)
            when = ("; when " + ", ".join(f"{k} is {v}" for k, v in form.when.items())
                    if form.when else "")
            chosen = ([(form.value, when)] if form.value is not None else
                      [(v, f" when the stage's {form.by_stage} is {k}")
                       for k, v in form.map.items()] if form.by_stage else
                      [(m.parameters[form.from_method].value,
                        f" under the {m.id} method ({form.from_method})")
                       for m in methods.all() if m.kind == (form.of or template.reads)
                       and form.from_method in m.parameters] if form.from_method else [])
            for value, when in chosen:
                options.append(KnowledgeOption(
                    title=f"{primary} = {value}{when} — what stage template {template.id} does",
                    how=form.rationale or f"The template sets {primary} = {value}{when}.",
                    kind="inputset", inputset=template.id,
                    value=str(value), cites=[c for c in [src] if c]))
        # one route per distinct value and reason: two agreeing are one alternative
        seen: set[str] = set()
        options = [o for o in options
                   if not (o.title in seen or seen.add(o.title))][:5]
    if passages:
        p0 = passages[0]
        options.append(KnowledgeOption(
            title=f"as documented: {p0.section} ({p0.source} {p0.version})",
            how=p0.text, kind="documented", cites=[p0.citation()]))
    lines = [f"{i + 1}. [{o.kind}] {o.title}" for i, o in enumerate(options)]
    return Observation(
        ok=True,
        summary=f"{len(options)} route(s) for {params_query(query)}; put them to the user by "
                f"name and cite each:\n" + "\n".join(lines),
        passages=passages, citations=[p.citation() for p in passages], versions=installed,
        options=options)
