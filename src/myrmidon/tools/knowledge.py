"""The knowledge tools: the shipped skills, the outside fact sources, the engines' own
documentation, and the lab's catalog.

Knowledge tools: the shipped skills, one tool for the external fact sources, and the
engines' own documentation.

``lookup``: RCSB PDB search, PubChem and the literature (arXiv + Crossref) are rarely called
and an agent client has web tools of its own, so they are one tool rather than three;
``fetch_pdb`` is a tool of its own because planting a file with provenance is harness work.

``knowledge_search`` is what the agent asks when it is not sure: verbatim, cited passages
of the installed engines' documentation, filtered to the installed version. Local, so it
needs no engine and every machine shows it; a ledger event, so `report` shows what was
consulted before a decision.

The lab's catalog, looked up in one call: the tools and the engines they need, the
published protocols priced on this machine, the stage templates and input sets, the methods
with their sourced values, and the observables each engine states.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import (
    InputSetHit,
    InputSetSource,
    Observation,
    ProtocolHit,
    failed,
)
from myrmidon.core.tool import ToolContext, tool
from myrmidon.core.tool_profiles import shown as shown_by
from myrmidon.knowledge.databases import (
    LitSearchParams,
    PdbSearchParams,
    PubchemParams,
    chem_component,
    lookup_pubchem,
    search_literature,
    search_pdb,
)
from myrmidon.knowledge.docs import (
    DocStore,
    Passage,
    documentation_sources,
    excerpt,
    params_query,
    read_skill_properties,
    release_series,
    skill_hit,
    study_skills,
    topics,
)


class LookupParams(BaseModel):
    source: Literal["pdb", "ligand", "pubchem", "literature"] = Field(
        description="pdb: full-text search of the RCSB PDB (entry ids for fetch_pdb); "
        "ligand: what a deposited residue code (LIG) is — name, formula, SMILES and "
        "the charge of the dictionary's reference form, not its protonation at the study's "
        "pH — from the PDB's chemical component dictionary; "
        "pubchem: a compound's formula, weight, net charge, SMILES and IUPAC name; "
        "literature: citable records from arXiv and Crossref"
    )
    query: str = Field(description="free text; for ligand a residue code; for pubchem a "
                       "name, SMILES or CID")
    max_results: int = Field(default=10, ge=1, le=50)
    query_type: str = Field(default="name", pattern="^(name|smiles|cid)$",
                            description="pubchem only: how to read the query")
    literature_source: str = Field(default="both", pattern="^(arxiv|crossref|both)$",
                                   description="literature only: which index")


@tool(
    "lookup",
    navigation=True,
    description="Look a fact up outside the study, citably: a PDB entry by full-text search "
                "(source=pdb), what a deposited ligand's residue code is (source=ligand), a "
                "compound's formula, weight, charge, SMILES and name from PubChem "
                "(source=pubchem), or literature with DOI or arXiv id (source=literature).",
    tags={"knowledge", "web"},
    needs_workspace=False,
)
def lookup(ctx: ToolContext, params: LookupParams) -> Observation:
    if params.source == "pdb":
        found = search_pdb(ctx, PdbSearchParams(query=params.query,
                                                max_results=params.max_results))
        return Observation(ok=found.ok, summary=found.summary, error=found.error,
                           source="rcsb-pdb", hits=found.hits)
    if params.source == "ligand":
        return chem_component(params.query)
    if params.source == "pubchem":
        found = lookup_pubchem(ctx, PubchemParams(query=params.query,
                                                  query_type=params.query_type))
        fields = ("cid", "name", "formula", "molecular_weight", "charge", "smiles", "iupac_name")
        return Observation(ok=found.ok, summary=found.summary, error=found.error,
                           source="pubchem", **{k: getattr(found, k) for k in fields})
    found = search_literature(ctx, LitSearchParams(
        query=params.query, max_results=min(params.max_results, 20),
        source=params.literature_source))
    return Observation(ok=found.ok, summary=found.summary, error=found.error,
                       source="literature", papers=found.papers)


class SkillLookupParams(BaseModel):
    skill: str = Field(
        default="",
        description="the skill to read in full. Empty lists what there is, with what each "
        "one is for.",
    )
    topic: str = Field(default="", description="a shared craft topic a skill names, read in "
                       "full in place of the skill")


@tool(
    "skill_lookup",
    navigation=True,
    description="How the agent turns a class of request into a study and drives it: what to "
    "decide, the protocol to start from, the observation that justifies each step, when to "
    "stop. Empty lists the skills, a name returns one, `topic` a craft topic they share.",
    tags={"knowledge"},
    needs_workspace=False,
)
def skill_lookup(ctx: ToolContext, params: SkillLookupParams) -> Observation:
    """Skills reach every driver through a tool, not through a client's private directory.

    `init-project` copies these into `.claude/skills/` and `.qwen/skills/`, which reaches
    only the clients that read those directories and neither agent loop. A session that
    cannot read the recipe for the pipeline it is running is the same failure as a hidden
    tool.

    A skill names ids and holds no science: the values are the input set's and
    the sequence the protocol's, which is why the description above promises neither.
    """
    root = ctx.workspace.root if ctx.workspace else None
    shared = topics()
    if params.topic:
        path = shared.get(params.topic)
        if path is None:
            return failed("SKILL_TOPIC_UNKNOWN",
                          f"no topic {params.topic!r}; there is: {', '.join(shared) or 'none'}",
                          "set topic to one of these")
        ref = ArtifactRef.from_path(path, "skill", root)
        # hashed into the event's inputs: the ledger says which topic text the study read
        return Observation(ok=True, summary=f"topic {params.topic}", content=path.read_text(),
                           topic=params.topic, sha256=ref.sha256, inputs=[ref])
    found = [(path.parent.name, read_skill_properties(path), path) for path in study_skills()]

    if params.skill:
        hit = next((f for f in found if f[0] == params.skill), None)
        if hit is None:
            known = ", ".join(f[0] for f in found) or "none"
            return failed("SKILL_UNKNOWN", f"no skill {params.skill!r}; there is: {known}",
                          "set skill to one of these, or leave it empty to list them")
        name, props, path = hit
        ref = ArtifactRef.from_path(path, "skill", root)
        return Observation(
            ok=True,
            summary=f"{name}: {props['description'][:160]}",
            skills=[skill_hit(name, props)],
            content=path.read_text(),
            skill_id=name,
            topics=list(shared),
            sha256=ref.sha256,
            # the SKILL.md is a file this call consumed: hashed into the event's inputs,
            # so the ledger says which skill *text* drove the study
            inputs=[ref],
        )

    listing = ", ".join(
        f"{n} ({p['question']})" if p["question"] else n for n, p, _ in found
    )
    return Observation(
        ok=True,
        summary=f"{len(found)} skill(s): {listing}"
        + ". Read one in full with skill_lookup skill=<name> before assembling that kind "
        "of study.",
        skills=[skill_hit(n, p) for n, p, _ in found],
    )


class KnowledgeOption(BaseModel):
    """One route the agent can put to the user: what it is, where it comes from."""
    title: str
    how: str  # one or two sentences, assembled from the sources named in `cites`
    kind: str  # "inputset" (an input set sets it) | "documented" (the manual's)
    cites: list[str] = Field(default_factory=list)
    inputset: str | None = None  # inputset id, for kind inputset
    value: str | None = None  # what that inputset sets


class KnowledgeSearchParams(BaseModel):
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


@tool(
    "knowledge_search",
    navigation=True,
    description="Search the installed engines' own documentation: verbatim passages for an option,"
                " keyword or method, each with page, section and version. Quote and cite the "
                "locator; a value it does not return is not documented.",
    tags={"knowledge"},
    needs_workspace=False,
)
def knowledge_search(ctx: ToolContext, params: KnowledgeSearchParams) -> Observation:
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


#: how many tools a tool lookup names
TOOL_HITS = 6


class CatalogLookupParams(BaseModel):
    kind: Literal["tool", "protocol", "inputset", "method", "observable"] = Field(
        default="inputset",
        description="what to look up: a tool for a job, a published protocol, a stage "
        "template or input set, a method's sourced values, an observable's engine terms")
    query: str = Field(
        default="",
        description="words to match, or an id (`<id>@v<N>` for an exact version). Empty "
        "lists the kind's whole catalog; a tool lookup needs the job in your own words")


def _tools(ctx: ToolContext, query: str) -> Observation:
    """Keyword overlap against the name, description and tags of every tool the profile
    shows, whether or not its engines are here: a tool whose engine this machine lacks is
    not in the model's list, and this names it rather than leave a script to reimplement it.
    A tool the profile does not show is never named, since the model cannot call it."""
    from myrmidon.core.tool import REGISTRY

    profiled = shown_by(ctx.config.tool_profile)
    specs = [s for s in REGISTRY.specs() if profiled is None or s.name in profiled]
    up = {name for name, info in ctx.engines.items() if getattr(info, "available", False)}
    missing = {s.name: sorted(s.requires - up) for s in specs if not s.requires <= up}
    words = {w for w in re.split(r"[^a-z0-9]+", query.lower()) if len(w) > 2}

    def score(spec) -> int:
        blob = f"{spec.name} {spec.description} {' '.join(sorted(spec.tags))}".lower()
        return sum(1 for w in words if w in blob)

    ranked = sorted(((score(s), s) for s in specs), key=lambda p: -p[0])
    hits = [s for n, s in ranked if n][:TOOL_HITS]
    shown = [s.name for s in hits if s.name not in missing]
    hidden = [s.name for s in hits if s.name in missing]

    def gist(spec) -> str:
        text = " ".join(spec.description.split())
        return text if len(text) <= 110 else text[:110].rsplit(" ", 1)[0] + "..."

    def tag(spec) -> str:
        needs = missing.get(spec.name)
        return f" [NOT AVAILABLE HERE: needs {', '.join(needs)}]" if needs else ""

    lines = [f"{s.name}{tag(s)}: {gist(s)}" for s in hits]
    summary = (f"{len(specs) - len(missing)} of {len(specs)} tools are available on this "
               "machine. "
               + ("\n".join(lines) if lines else f"no tool matches {query!r}"))
    if hidden:
        summary += (f"\n{len(hidden)} of these need an engine this machine does not have "
                    f"({', '.join(missing[hidden[0]])} for {hidden[0]}). Do not reimplement "
                    "one: name it and stop, so the user can install the engine or move to a "
                    "machine that has it.")
    return Observation(ok=bool(hits), summary=summary, shown=shown, hidden=hidden)


def _protocol_hit(ctx: ToolContext, w, *, full: bool = False) -> ProtocolHit:
    from myrmidon.execution.pace import price_protocol, read_paces

    prices = price_protocol(w, ctx.config.compute, read_paces(ctx.config.studies_root))
    return ProtocolHit(
        id=w.id,
        title=w.title,
        applicability=w.applicability,
        system_class=w.system_class,
        scope=w.scope,
        layer=w.layer,
        version=w.version,
        given=w.given,
        stages=[{**s.model_dump(mode="json", exclude_none=True, exclude_defaults=not full),
                 **({"core_h": prices[s.name].core_h} if prices[s.name].core_h else {})}
                for s in w.stages],
        deliverables=[d.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
                      for d in w.deliverables] if full else [],
        hamiltonian=(w.hamiltonian.model_dump(mode="json", exclude_none=True, exclude={"mm"})
                     if w.hamiltonian is not None else None),
        total_core_h=round(sum(p.core_h or 0.0 for p in prices.values()), 3),
        unpriced=[f"{name} ({p.basis})" for name, p in prices.items() if p.core_h is None],
        citations=[s.text for s in w.sources] if full else [],
        pitfalls=w.pitfalls,
        notes=w.notes if full else "",
    )


def _adjustable(inputset) -> tuple[dict, dict]:
    """(rationale, derivable) — why each value is what it is, and how to obtain the ones
    the input set refuses to supply.

    There is no third map of pre-approved "tunable" keys: an input set's author, who has
    never seen the study, cannot know which parameter the researcher came to vary, so a
    value set otherwise is said each time, with the why.
    """
    rationale, derivable = {}, {}
    for key, spec in inputset.parameters.items():
        if spec.rationale:
            rationale[key] = spec.rationale
        if spec.derivable:
            derivable[key] = spec.derivable
    return rationale, derivable


def _inputset_hit(inputset, *, full: bool = False, values: bool = False) -> InputSetHit:
    """Project an InputSet onto the wire shape.

    A listing returns the compact summary a mandate needs (`required_from_user`, `derivable`,
    `pitfalls`) so the result stays well within the client's output cap; several sets named
    by id add their parameter maps (``values``); one set by id returns its full parameter
    map, rationale and sources.
    """
    rationale, derivable = _adjustable(inputset)
    required = {
        key: spec.derivable or "ask the user"
        for key, spec in inputset.unsupplied().items()
    }
    if not full:
        # a listing names what each set leaves open in a clause; one set by id says why
        def clause(text: str) -> str:
            first = text.split(". ")[0].split("; ")[0]
            return first if len(first) <= 90 else first[:89] + "…"

        return InputSetHit(
            id=inputset.id,
            title=inputset.title,
            applicability="",
            system_class=inputset.system_class,
            scope=inputset.scope,
            layer=inputset.layer,
            version=inputset.version,
            renders=inputset.renders,
            required_from_user={k: clause(v) for k, v in required.items()},
            derivable={k: clause(v) for k, v in derivable.items()},
            parameters=inputset.values() if values else {},
        )
    return InputSetHit(
        id=inputset.id,
        title=inputset.title,
        applicability=inputset.applicability,
        system_class=inputset.system_class,
        scope=inputset.scope,
        layer=inputset.layer,
        version=inputset.version,
        renders=inputset.renders,
        parameters=inputset.values(),
        required_from_user=required,
        rationale=rationale,
        derivable=derivable,
        sources=[InputSetSource(**s.model_dump()) for s in inputset.sources],
        citations=inputset.citations,
        pitfalls=inputset.pitfalls,
        validated_by=inputset.validated_by,
        notes=inputset.notes,
    )


#: where a key read from the run before comes from, in words
FROM_RUN_WORDS = ("the final ionic temperature of the collected run the stage starts from, "
                  "read from its log at render, unless temperature_k.start_k is stated")


def _said(form, reads: str):
    """Where a template's key takes its value from, in words: its source, then what shapes
    it — the states it is written in, a default, its unit, the numbers beside it, how often
    it repeats."""
    from myrmidon.knowledge.methods import FROM_RUN

    if form.value is not None and not (form.when or form.repeat):
        return form.value
    if form.value is not None:
        out = f"{form.value}"
    elif form.from_stage in FROM_RUN:
        out = FROM_RUN_WORDS
    elif form.from_stage:
        out = f"the stage's {form.from_stage}"
    elif form.from_method:
        out = f"the {form.of or reads} method's {form.from_method}"
    elif form.from_system:
        out = f"read from the system ({form.from_system})"
    else:
        out = f"by the stage's {form.by_stage}: " + ", ".join(
            f"{k} -> {v}" for k, v in form.map.items())
    if form.with_:
        out += " then " + " ".join(str(v) for v in form.with_)
    if form.unit:
        out += f", in {form.unit}"
    if form.default is not None:
        out += f", else {form.default}"
    if form.repeat:
        out += f", once per {form.repeat.replace('_', ' ')}"
    if form.when:
        out += "; when " + ", ".join(f"{k} is {v}" for k, v in form.when.items())
    return out


def _template_hit(template, store, *, full: bool = False, values: bool = False) -> InputSetHit:
    """A stage template on the wire, as an input set is: what a stage of its kinds renders,
    each key with where its value comes from."""
    from myrmidon.knowledge.methods import FROM_RUN, flattened, with_inherited

    template = with_inherited(template, store)
    forms, sources = flattened(template, store)
    return InputSetHit(
        id=template.id, title=template.title,
        applicability=template.applicability if full else "",
        system_class=f"{', '.join(template.kinds)} stages, {', '.join(template.regimes)}",
        scope=template.scope, layer=template.layer, version=template.version,
        renders=template.renders,
        parameters={k: _said(f, template.reads) for k, f in forms.items()}
        if full or values else {},
        # what the stage must state for the file to be written; what the render reads from
        # the run before (a ramp's start) is derivable, not the researcher's
        required_from_user={k: f"the stage's {f.from_stage}" for k, f in forms.items()
                            if f.required and f.from_stage and f.from_stage not in FROM_RUN},
        derivable={k: FROM_RUN_WORDS for k, f in forms.items() if f.from_stage in FROM_RUN},
        rationale={k: f.rationale for k, f in forms.items() if f.rationale} if full else {},
        sources=[InputSetSource(**x.model_dump()) for x in sources] if full else [],
        pitfalls=template.pitfalls,
    )


def _protocols(ctx: ToolContext, q: str) -> Observation:
    from myrmidon.knowledge.methods import ProtocolStore

    store = ctx.protocols or ProtocolStore.default()
    if q:
        try:
            exact, _ = store.get_versioned(q)
            return Observation(
                ok=True,
                summary=f"1 published pipeline matched: {exact.id}@v{exact.version}. "
                f"To price its stages for the mandate: protocol_preview "
                f"protocol={exact.id}.",
                protocols=[_protocol_hit(ctx, exact, full=True)],
            )
        except KeyError:
            pass
    found = store.search(q) if q else sorted(store.all(), key=lambda w: w.id)
    full = len(found) == 1
    hits = [_protocol_hit(ctx, w, full=full) for w in found]
    what = f"matching {q!r}" if q else "the whole store"
    first = hits[0].id if hits else "<id>"
    return Observation(
        ok=True,
        summary=f"{len(hits)} published pipeline(s), {what}. To price one for the "
        f"mandate: protocol_preview protocol={first}. Each is a starting point — adapt "
        "it, or carry out stages of your own and cite none.",
        protocols=hits,
    )


def _methods(q: str) -> Observation:
    """One method by id, at the version named when ``@v<N>`` is given, or those matching."""
    from myrmidon.knowledge.methods import MethodStore, method_context

    store = MethodStore.default()
    try:
        method, wanted = store.get_versioned(q)
    except KeyError:
        found = store.search(q) if q else sorted(store.all(), key=lambda m: m.id)
    else:
        if wanted is not None and str(method.version) != wanted:
            return failed("METHOD_OTHER_VERSION", f"{method.id} is loaded at v{method.version}",
                          f"query: {method.ref}")
        found = [method]
    if not found:
        return Observation(ok=True, summary=f"no method matches {q!r}; an empty query lists "
                           "them all")
    card = method_context(found)
    return Observation(ok=True, summary=card.compact(),
                       method_context=card.model_dump(mode="json"))


def _observables(ctx: ToolContext, named: str) -> Observation:
    """What each property offered reports (``observable_contracts``), or the one named;
    with a study's mandate, which of them each stage's engine states."""
    from myrmidon.analysis.observables import OBSERVABLES, observable_contracts
    from myrmidon.analysis.resolve import reader_of
    from myrmidon.core.mandate import read_mandate

    contracts = observable_contracts([named] if named else None)
    if not contracts:
        return failed("OBSERVABLE_UNKNOWN", f"no property {named!r} is offered here",
                      "an empty query lists every property")
    mandate = read_mandate(ctx.workspace) if ctx.workspace is not None else None
    stages = {s.name: [c["name"] for c in contracts
                       if OBSERVABLES[c["name"]].stated_by == "extractor"
                       or reader_of(c["name"], s) is not None]
              for s in (mandate.method.stages if mandate else [])}
    return Observation(ok=True, summary="; ".join(
        f"{c['name']}: {c['meaning']} ("
        + ", ".join(f"{e['engine']}: {e['term']}, {e['unit']}" for e in c["stated_by"]) + ")"
        for c in contracts), observables=contracts, **({"by_stage": stages} if stages else {}))


def _inputsets(ctx: ToolContext, q: str) -> Observation:
    from myrmidon.knowledge.inputsets import InputSetStore
    from myrmidon.knowledge.methods import Template, TemplateStore

    store = ctx.inputsets if ctx.inputsets is not None else InputSetStore.default()
    templates = TemplateStore.default()
    # the sets and templates the query names by id: one alone in full, several with values
    sets = store.all()
    chosen = [t for t in templates.all() if t.kinds]  # the ones a stage is told with
    by_name = {**{t.id: t for t in chosen},
               **{a: s for s in sets for a in getattr(s, "aliases", ())},
               **{s.id: s for s in sets}}  # an id before any alias
    named = []
    for word in q.replace(",", " ").split():
        name = word.strip(".;:()[]'\"").removeprefix("inputset:").partition("@")[0]
        found = by_name.get(name)
        if found is not None and found not in named:
            named.append(found)

    def hit(item, *, full: bool = False, values: bool = False) -> InputSetHit:
        if isinstance(item, Template):
            return _template_hit(item, templates, full=full, values=values)
        return _inputset_hit(item, full=full, values=values)

    if named:
        alone = len(named) == 1
        return Observation(
            ok=True,
            summary=f"{len(named)} named: " + ", ".join(
                f"{p.id}@v{p.version} ({p.layer})" for p in named)
            + ("" if alone else "; each with its values — name one alone for its rationale "
               "and sources"),
            inputsets=[hit(p, full=alone, values=True) for p in named],
        )
    listing = not q
    leaves = {t.id for t in chosen}
    hits = (sorted([*sets, *chosen], key=lambda p: p.id) if listing else
            [*store.search(q), *(t for t in templates.search(q) if t.id in leaves)])
    full = len(hits) == 1
    if listing:
        summary = (f"{len(chosen)} stage template(s) and {len(sets)} input set(s); pass "
                   "query='<id>' for one's keys, where each value comes from, and sources")
    else:
        summary = f"{len(hits)} matched" + (
            f"; best: {hits[0].id}@v{hits[0].version} ({hits[0].layer})" if hits else
            " — an empty query lists them all")
    return Observation(ok=True, summary=summary, inputsets=[hit(p, full=full) for p in hits])


@tool(
    "catalog_lookup",
    navigation=True,
    description="The lab's catalog by kind: the tool for a job, even one whose engine is not "
    "here (ask before scripting what an engine computes); published protocols priced here, a "
    "starting point, never a rule; what a stage renders, key by key; a method's sourced "
    "values; each observable's engine terms.",
    tags={"knowledge", "inputsets"},
    needs_workspace=False,
)
def catalog_lookup(ctx: ToolContext, params: CatalogLookupParams) -> Observation:
    q = params.query.strip()
    if params.kind == "tool":
        return _tools(ctx, q)
    if params.kind == "protocol":
        return _protocols(ctx, q)
    if params.kind == "method" or q.startswith("method:"):  # a cited method, by its citation
        return _methods(q)
    if params.kind == "observable":
        return _observables(ctx, q.removeprefix("observable:"))
    return _inputsets(ctx, q)
