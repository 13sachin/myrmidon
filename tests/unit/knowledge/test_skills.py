"""A skill says the moves and the decisions; it does not hold science.

A `SKILL.md` or a shared topic is prose with no schema, no source field, no store and no
parser, so a box clearance, a QM padding or a convergence criterion stated there would be
unsourced, unversioned and untested: a physical value is an input set's or a method's. These
tests walk what ships, collect offenders, one assert per rule. The value lint catches the
number that leaked, not the science that did: that is what review is for.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

try:
    import skills_ref  # noqa: F401
except ImportError as exc:  # pragma: no cover - the environment, not the code, is wrong
    raise ImportError(
        "skills-ref is a dev dependency: without it read_skill_properties() falls back to a "
        "parser that ignores licence and compatibility, and these contracts judge the wrong "
        'thing. Install it with `pip install -e ".[dev]"`.'
    ) from exc

from myrmidon.core.tool import REGISTRY
from myrmidon.knowledge.docs import read_skill_properties, skill_catalogue, study_skills, topics

# a skill is read in full, every time, by a model paying for the context: counted in words,
# so a table, a bullet or a blank line costs nothing a sentence would not
SKILL_WORDS = 650
TOPIC_WORDS = 500

SECTIONS = ["## Scope", "## Decisions", "## Workflow", "## Topics on demand", "## Reporting"]
TOPIC_LINK = re.compile(r'skill_lookup\(topic="([^"]+)"\)')

# A value that leaked into prose: a number with a physical unit, or a number assigned. A
# pseudopotential's valence (ZV=10) and an orbital label (2s2p, 3d) are a file's identity,
# not a value to source.
UNITS = (r"nm|ps|fs|ns|K\b|bar|core-h|a\.u\.|Å|°|kg/m|steps?|iterations?|frames?|%|Hartree"
         r"|Ry\b|bohr|Ha\b|kJ|kcal")
NUMBER_WITH_UNIT = re.compile(rf"\d(?:\.\d+)?(?:e-?\d+)?\s*(?:{UNITS})")
ASSIGNMENT = re.compile(r"(?<!\bZV)\s*=\s*-?\d")


def _body(path: Path) -> str:
    text = path.read_text()
    return text.split("---", 2)[2] if text.startswith("---") else text


@pytest.fixture(scope="module")
def skills() -> list[tuple[str, dict[str, str], str]]:
    found = [(p.parent.name, read_skill_properties(p), _body(p)) for p in study_skills()]
    assert found, "no skills ship"
    return found


def test_a_skill_has_the_five_sections_its_budget_and_names_registered_tools(skills):
    """Every skill is read the same way: when it is the one, what the researcher decides,
    the moves, the topics it pulls, what is reported. The tools and stage templates it
    declares are the registry's, so a renamed tool fails here rather than in a session."""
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
        if len(body.split()) > SKILL_WORDS:
            offenders.append(f"{name}: {len(body.split())} words, over {SKILL_WORDS}")
        offenders += [f"{name}: no tool {t}" for t in props["tools"].split()
                      if t not in registered]
        offenders += [f"{name}: no stage template {t}" for t in props["stages"].split()
                      if t not in templates]
    assert not offenders, "\n  ".join(offenders)


def test_every_topic_a_skill_names_ships_and_every_topic_is_named(skills):
    """A topic is reached only through a skill's pointer: one named and missing is a dead
    pull, one shipped and never named is never read."""
    shipped = topics()
    named = {t for _, _, body in skills for t in TOPIC_LINK.findall(body)}
    named |= {t for path in shipped.values() for t in TOPIC_LINK.findall(path.read_text())}
    over = [f"{n}: {len(p.read_text().split())} words" for n, p in shipped.items()
            if len(p.read_text().split()) > TOPIC_WORDS]
    assert (sorted(named - set(shipped)), sorted(set(shipped) - named), over) == ([], [], [])


def test_the_opening_menu_offers_the_study_skills_and_no_topic():
    assert [name for name, _ in skill_catalogue()] == [p.parent.name for p in study_skills()]
    assert not any(name.startswith("_") for name, _ in skill_catalogue())


# (skill, topic, refusal code or None, the file read and hashed into the ledger)
LOOKUPS = [
    ("qmmm-simulation", "", None, "qmmm-simulation/SKILL.md"),
    ("", "pseudopotentials-and-cutoff", None, "_topics/pseudopotentials-and-cutoff.md"),
    ("classical-md", "structure-curation", None, "_topics/structure-curation.md"),
    ("", "absent", "SKILL_TOPIC_UNKNOWN", None),
    ("absent", "", "SKILL_UNKNOWN", None),
]


@pytest.mark.parametrize("skill,topic,code,read", LOOKUPS)
def test_a_skill_or_topic_read_is_hashed_into_the_call(ctx, skill, topic, code, read):
    obs = REGISTRY.call("skill_lookup", ctx, {"skill": skill, "topic": topic})
    assert (obs.error.code if obs.error else None) == code, obs.summary
    assert [a.path.endswith(read) for a in obs.inputs] == ([True] if read else [])


def test_no_value_leaks_into_skill_or_topic_prose(skills):
    """Lint, not proof. A number with a unit, or one assigned, is a value, and a value has a
    source, an applicability and a version a skill has nowhere to put."""
    texts = [(name, body) for name, _, body in skills]
    texts += [(f"_topics/{n}", p.read_text()) for n, p in topics().items()]
    offenders = [f"{name}: {line.strip()[:90]}" for name, text in texts
                 for line in text.splitlines()
                 if NUMBER_WITH_UNIT.search(line) or ASSIGNMENT.search(line)]
    assert not offenders, "a value is stated in skill prose:\n  " + "\n  ".join(offenders)


# (a line of skill prose, whether the lint calls it a value)
LINES = [("`distance_nm=1.0`", True), ("at 300 K", True), ("`ref_t=300`", True),
         ("a cutoff of 70 Ry", True), ("magnesium at ZV=10", False), ("2s2p semicore", False),
         ("a 3d metal", False)]


@pytest.mark.parametrize("line,leaks", LINES)
def test_the_value_lint_tells_a_value_from_a_files_identity(line, leaks):
    assert bool(NUMBER_WITH_UNIT.search(line) or ASSIGNMENT.search(line)) is leaks
