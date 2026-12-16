"""A skill holds the scientific procedure; the numbers it relies on live elsewhere.

`SKILL.md` and `_topics/*.md` say how to curate the system, compose or adapt a Protocol for
the biochemical context, judge diagnostics between stages, branch or recover, and report. A
numerical constant or tolerance (a box clearance, a QM padding, a convergence criterion)
belongs in a sourced Method or Input Set (`knowledge/methods/*.yaml`,
`knowledge/inputsets/*.yaml`), which carries a source, an applicability and a version: a
`SKILL.md` states none. A topic defines the quantities it teaches, so it may write a formula,
and it may state a physical regime where the `## ` section stating it cites the literature
(`doi:`) or the engine's manual. `_leaks` enforces that boundary.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from inspect import getsource
from pathlib import Path
from textwrap import dedent

import pytest

try:
    import skills_ref  # noqa: F401
except ImportError as exc:  # pragma: no cover - the environment, not the code, is wrong
    raise ImportError(
        "These contracts require the Agent Skills parser. "
        'Install it with `pip install -e ".[dev]"`.'
    ) from exc

from myrmidon.core.tool import REGISTRY
from myrmidon.knowledge.docs import (
    PART_CHARS,
    SkillLookupRequest,
    lookup_skill,
    read_skill_properties,
    skill_catalogue,
    study_skills,
    topics,
)

# progressive-disclosure bounds, aligned with the Agent Skills standard: a skill is read in
# full when it is the one, a topic only when pulled
SKILL_LINES = 400
TOPIC_LINES = 300

SECTIONS = [
    "## Scope", "## Workflow", "## Decisions", "## Topics on demand", "## Reporting",
]
TOPIC_LINK = re.compile(r'skill_lookup\(topic="([^"]+)"\)')
PAGE_LINK = re.compile(r'skill_lookup\((?:skill|topic)="([^"]+)"\)')
POINTER_LINE = re.compile(
    r"^[ \t]*(?:(?:[-*+] |\d+\. )?(?:For [^.!?\n]+,\s+)?"
    r"(?:read|see|follow)\s+[^.!?\n]*?"
    rf"`{PAGE_LINK.pattern}`\.?|\|[^|\n]*\|[ \t]*`{PAGE_LINK.pattern}`[ \t]*\|)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

STUDY_TERMS = [
    ("mandate", r"mandates?"),
    ("referee", r"referees?"),
    ("critic", r"critics?"),
    ("phase", r"phases?"),
    ("end your turn", r"end your turn"),
]
# (page, exempt phrase, reason)
STUDY_TERM_EXCEPTIONS = [
    ("troubleshooting", "under a mandate",
     "The diagnosis includes remaining spend when the run has an approval."),
    ("covalent-qmmm-boundary", "stated in the mandate if one applies",
     "The charge remainder is a researcher decision and may be recorded in the approval."),
    ("pseudopotentials-and-cutoff", "a mandate lock targeting the code the refusal names",
     "The deliberate XC mismatch needs an approval tied to the refusal."),
]

# (repeated text, pages, reason)
PARAGRAPH_EXCEPTIONS = [
    ("Stop when:", {"classical-md", "qmmm-simulation", "trajectory-analysis", "troubleshooting"},
     "A label introducing each skill's own stop conditions."),
]
PARAGRAPH_BREAK = re.compile(
    r"\n[ \t]*\n|^#{1,6}[ \t]+[^\n]*$|^[ \t]*(?:[-*+] |\d+\. )", re.MULTILINE,
)

# A value that leaked into prose: a number with a physical unit, or a number assigned. A
# pseudopotential's valence (ZV=10) and an orbital label (2s2p, 3d) are a file's identity,
# not a value to source.
UNITS = (r"nm|ps|fs|ns|K\b|bar|core-h|a\.u\.|Å|°|kg/m|steps?|iterations?|frames?|%|Hartree"
         r"|Ry\b|bohr|Ha\b|kJ|kcal")
NUMBER_WITH_UNIT = re.compile(rf"\d(?:\.\d+)?(?:e-?\d+)?\s*(?:{UNITS})")
ASSIGNMENT = re.compile(r"(?<!\bZV)\s*=\s*-?\d")
# what sources a number a topic states: a DOI, or the manual of an engine
TOPIC_SOURCE = re.compile(
    r"\bdoi:\s*10\.\d{4,9}/\S+|https://(?:manual\.gromacs\.org|gitlab\.com/mimic-project)/\S+",
    re.IGNORECASE,
)


def _leaks(name: str, text: str) -> list[str]:
    """The lines of a skill (`<skill>`) or a topic (`_topics/<topic>`) that state a value
    with nowhere to source it: in a skill any number with a unit or assigned, in a topic a
    number with a unit in a `## ` section that cites no source."""
    if name.startswith("_topics/"):
        lines = [line for section in re.split(r"(?=^## )", text, flags=re.M)
                 if not TOPIC_SOURCE.search(section)
                 for line in section.splitlines() if NUMBER_WITH_UNIT.search(line)]
    else:
        lines = [line for line in text.splitlines()
                 if NUMBER_WITH_UNIT.search(line) or ASSIGNMENT.search(line)]
    return [f"{name}: {line.strip()[:90]}" for line in lines]


def _body(path: Path) -> str:
    text = path.read_text()
    boundary = "---" if path.name == "SKILL.md" else "---\n"
    return text.split(boundary, 2)[2] if text.startswith(boundary) else text


@pytest.fixture(scope="module")
def skills() -> list[tuple[str, dict[str, str], str]]:
    found = [(p.parent.name, read_skill_properties(p), _body(p)) for p in study_skills()]
    assert found, "no skills ship"
    return found


def test_a_skill_has_the_five_sections_its_line_bound_and_names_registered_tools(skills):
    """Each skill keeps its five sections in order and declares tools and stage
    templates from the registry."""
    import myrmidon.tools as basic
    from myrmidon.knowledge.methods import TemplateStore

    basic.register_all()
    registered = {spec.name for spec in REGISTRY.specs()}
    templates = {t.id for t in TemplateStore.builtin().all()}
    offenders = []
    for name, props, body in skills:
        headings = [line for line in body.splitlines() if line.startswith("## ")]
        if headings != SECTIONS:
            offenders.append(f"{name}: sections {headings}")
        if props["name"] != name:
            offenders.append(f"{name}: frontmatter names {props['name']}")
        if len(body.splitlines()) > SKILL_LINES:
            offenders.append(f"{name}: {len(body.splitlines())} lines, over {SKILL_LINES}")
        offenders += [f"{name}: no tool {t}" for t in props["tools"].split()
                      if t not in registered]
        offenders += [f"{name}: no stage template {t}" for t in props["stages"].split()
                      if t not in templates]
    assert not offenders, "\n  ".join(offenders)


def test_a_task_skill_starts_its_workflow_in_the_first_part(ctx, skills):
    offenders = []
    for name, _, _ in skills:
        obs = lookup_skill(ctx, SkillLookupRequest(skill=name))
        if not obs.ok or "## Workflow" not in obs.content.splitlines():
            offenders.append(name)
    assert not offenders, "Workflow missing from the first part: " + ", ".join(offenders)


@pytest.mark.parametrize("term,pattern", STUDY_TERMS, ids=[term for term, _ in STUDY_TERMS])
def test_task_and_method_pages_keep_study_terms_in_pointers(skills, term, pattern):
    pages = skills + [(n, read_skill_properties(p), _body(p)) for n, p in topics().items()]
    word = re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE)
    offenders = []
    for name, props, body in pages:
        if props["kind"] not in {"task", "method"}:
            continue
        prose = " ".join(POINTER_LINE.sub("", body).split())
        for page, phrase, _reason in STUDY_TERM_EXCEPTIONS:
            if name == page:
                prose = prose.replace(phrase, " ", 1)
        if word.search(prose):
            offenders.append(name)
    assert not offenders, f"{term} outside a pointer: " + ", ".join(offenders)


def test_no_paragraph_occurs_in_two_pages(skills):
    pages = [(n, body) for n, _, body in skills] + [(n, _body(p)) for n, p in topics().items()]
    exceptions = {paragraph: names for paragraph, names, _reason in PARAGRAPH_EXCEPTIONS}
    occurrences = defaultdict(set)
    for name, body in pages:
        for block in PARAGRAPH_BREAK.split(body):
            paragraph = " ".join(block.split())
            if paragraph:
                occurrences[paragraph].add(name)
    offenders = [
        f"{', '.join(sorted(names))}: {paragraph}"
        for paragraph, names in occurrences.items()
        if len(names) > 1 and not names <= exceptions.get(paragraph, set())
    ]
    assert not offenders, "paragraphs repeated across pages:\n  " + "\n  ".join(offenders)


def test_topic_pointers_resolve_and_every_topic_has_a_pointer(skills):
    """Every topic has a pointer and every topic pointer resolves."""
    shipped = topics()
    named = {t for _, _, body in skills for t in TOPIC_LINK.findall(body)}
    named |= {t for path in shipped.values() for t in TOPIC_LINK.findall(_body(path))}
    over = [f"{n}: {lines} lines, over {TOPIC_LINES}"
            for n, p in shipped.items() if (lines := len(_body(p).splitlines())) > TOPIC_LINES]
    assert (sorted(named - set(shipped)), sorted(set(shipped) - named), over) == ([], [], [])


def test_the_index_groups_every_page_and_its_links_in_one_part(ctx, skills):
    pages = skills + [(n, read_skill_properties(p), _body(p)) for n, p in topics().items()]
    names = {name for name, _, _ in pages}
    assert len(names) == len(pages)
    obs = lookup_skill(ctx, SkillLookupRequest())
    assert obs.ok and obs.next_offset is None and len(obs.content) <= PART_CHARS
    assert [(hit.name, hit.description, hit.question) for hit in obs.skills] == [
        (n, props["description"], props["question"]) for n, props, _ in skills]
    assert obs.topics == list(topics())
    rows = {}
    for section in obs.content.split("## ")[1:]:
        kind, *lines = section.splitlines()
        for line in filter(None, lines):
            name, details = line.removeprefix("- ").split(" — ", 1)
            question, *links = details.split(" | ")
            assert name not in rows
            rows[name] = (kind.lower(), question, dict(link.split(" ", 1) for link in links))
    assert rows.keys() == names
    tasks = {n for n, _, _ in skills}
    studies = {n for n, props, _ in pages if props["kind"] == "study"}
    for name, props, body in pages:
        kind, question, links = rows[name]
        assert props["name"] == name
        assert kind == props["kind"] and kind in {"task", "method", "study", "booking"}, name
        assert (kind == "task") == (name in tasks), name
        assert question.strip() and question == props["question"], name
        uses = props["uses"].split()
        assert set(uses) == set(PAGE_LINK.findall(body)) <= names, name
        assert links.get("uses", "") == ", ".join(uses), name
        assert links.get("study", "") == props["study"], name
        assert not props["study"] or props["study"] in studies, name
    assert rows["qmmm-simulation"][2]["study"] == "active-site-qmmm"
    assert rows["force-matching"][2]["study"] == "force-matching-study"
    assert "force-matching" in rows["force-matching-fitting"][2]["uses"].split(", ")
    assert "force-matching-fitting" in rows["study-review"][2]["uses"].split(", ")
    assert "troubleshooting" in rows["qmmm-region-preparation"][2]["uses"].split(", ")


def test_the_opening_menu_offers_the_study_skills_and_no_topic():
    assert [name for name, _ in skill_catalogue()] == [p.parent.name for p in study_skills()]
    assert not any(name.startswith("_") for name, _ in skill_catalogue())


# (skill, topic, refusal code or None, the file read and hashed into the ledger)
LOOKUPS = [
    ("classical-md", "structure-curation", None, "_topics/structure-curation.md"),
    ("", "absent", "SKILL_TOPIC_UNKNOWN", None),
    ("absent", "", "SKILL_UNKNOWN", None),
    # either argument takes either kind, and the words a model looks guidance up by
    ("study-review", "", None, "_topics/study-review.md"),
    ("", "classical-md", None, "classical-md/SKILL.md"),
    ("trajectory-analysis", "", None, "trajectory-analysis/SKILL.md"),
    ("", "orientation", None, "_topics/how-the-harness-works.md"),
    ("", "booking-compute", None, "_topics/booking-compute.md"),
    ("", "force-matching-study", None, "topics/force-matching-study.md"),
    ("", "qm-region-thermalisation", None, "topics/qm-region-thermalisation.md"),
    ("", "pocket-and-process-metrics", None, "_topics/pocket-and-process-metrics.md"),
    ("anneal", "", None, "qmmm-simulation/SKILL.md"),
    ("re-anneal", "", None, "qmmm-simulation/SKILL.md"),
    ("", "nve", None, "qmmm-simulation/SKILL.md"),
    ("", "equilibration", None, "qmmm-simulation/SKILL.md"),
    ("equilibrate", "", None, "qmmm-simulation/SKILL.md"),
]


@pytest.mark.parametrize("skill,topic,code,read", LOOKUPS)
def test_a_skill_or_topic_read_is_hashed_into_the_call(ctx, skill, topic, code, read):
    obs = REGISTRY.call("skill_lookup", ctx, {"skill": skill, "topic": topic})
    assert (obs.error.code if obs.error else None) == code, obs.summary
    assert [a.path.endswith(read) for a in obs.inputs] == ([True] if read else [])


def test_booking_topic_names_refusals_defined_by_the_gate():
    from myrmidon.core.mandate import Allowance
    from myrmidon.execution.gate import submission_gate

    path = topics()["booking-compute"]
    assert read_skill_properties(path)["kind"] == "booking"
    codes = set(re.findall(r"^- `([A-Z_]+)`", _body(path), re.M))
    assert codes == {"MANDATE_ABSENT", "ALLOWANCE_MAX_JOB", "ALLOWANCE_CEILING"}
    defined = {node.value for source in (submission_gate, Allowance.refusal)
               for node in ast.walk(ast.parse(dedent(getsource(source))))
               if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert codes <= defined


def test_a_text_longer_than_a_result_is_read_in_parts_and_a_name_unknown_lists_both_kinds(ctx):
    whole = _body(topics()["active-site-qmmm"])
    parts, offset = [], 0
    while offset is not None:
        obs = REGISTRY.call("skill_lookup", ctx, {"topic": "active-site-qmmm", "offset": offset})
        assert len(obs.content) <= PART_CHARS
        parts.append(obs.content)
        offset = obs.next_offset
    unknown = REGISTRY.call("skill_lookup", ctx, {"skill": "absent"})
    assert ("".join(parts), "classical-md" in unknown.error.message,
            "active-site-qmmm" in unknown.error.message) == (whole, True, True)


def test_no_value_leaks_into_skill_or_topic_prose(skills):
    """Lint, not proof. A number with a unit, or one assigned, is a value, and a value has a
    source, an applicability and a version a skill has nowhere to put; a topic's section
    puts the source beside the regime it states."""
    offenders = [o for name, _, body in skills for o in _leaks(name, body)]
    offenders += [o for n, p in topics().items() for o in _leaks(f"_topics/{n}", p.read_text())]
    assert not offenders, "a value is stated unsourced:\n  " + "\n  ".join(offenders)


SOURCE = "Cleland and Kreevoy, doi:10.1126/science.8016649."
# (skill or topic, its text, the lines that leak)
LEAKS = [
    ("qmmm-simulation", f"## Workflow\n\nA contact under 2.5 Å is short. {SOURCE}\n",
     [f"qmmm-simulation: A contact under 2.5 Å is short. {SOURCE}"]),
    ("_topics/metrics", f"## Sourced\n\n{SOURCE}\n\n## Unsourced\n\nUnder 2.5 Å it is short.\n",
     ["_topics/metrics: Under 2.5 Å it is short."]),
    ("_topics/metrics", "# Metrics\n\nClosed shell: S = 0.\n\n## Regimes\n\nτ5 = (β - α) / 60\n"
     f"A low-barrier bond spans 2.45–2.60 Å. {SOURCE}\n", []),
]


@pytest.mark.parametrize("name,text,leaks", LEAKS)
def test_a_topic_sources_a_regime_in_its_section_and_a_skill_states_none(name, text, leaks):
    assert _leaks(name, text) == leaks
