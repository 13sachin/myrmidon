"""The knowledge tools: the shipped skills, the outside fact sources, the engines' own
documentation, and the lab's catalog.

``lookup``: RCSB PDB search, PubChem and the literature (arXiv + Crossref) are rarely called
and an agent client has web tools of its own, so they are one tool rather than three;
``fetch_pdb`` is a tool of its own because planting a file with provenance is harness work.

``knowledge_search`` is what the agent asks when it is not sure: verbatim, cited passages
of the installed engines' documentation, filtered to the installed version. Local, so it
needs no engine and every machine shows it; a ledger event, so `report` shows what was
consulted before a decision.

Each tool is its schema and one call into its step (knowledge/databases.py,
knowledge/docs.py, orchestration/catalog.py); a catalog look-up of tools names only those
the profile shows.
"""

from __future__ import annotations

from pydantic import Field

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.knowledge.databases import LookupRequest, lookup_external
from myrmidon.knowledge.docs import (
    KnowledgeSearchRequest,
    SkillLookupRequest,
    lookup_skill,
    search_knowledge,
)
from myrmidon.orchestration.catalog import CatalogLookupRequest, lookup_catalog
from myrmidon.tools.profiles import shown as shown_by


class LookupParams(LookupRequest):
    pass


@tool(
    lookup_external,
    description="Look a fact up outside the study, citably: a PDB entry by full-text search "
                "(source=pdb), what a deposited ligand's residue code is (source=ligand), a "
                "compound's formula, weight, charge, SMILES and name from PubChem "
                "(source=pubchem), or literature with DOI or arXiv id (source=literature).",
    tags={"knowledge", "web"},
)
def lookup(ctx: ToolContext, params: LookupParams) -> Observation:
    return lookup_external(ctx, params)


class SkillLookupParams(SkillLookupRequest):
    again: bool = Field(default=False, description="return a text this session already "
                        "holds once more")


@tool(
    lookup_skill,
    description="How the agent turns a class of request into a study and drives it: what to "
    "decide, the protocol to start from, the observation that justifies each step, when to "
    "stop. Empty lists the skills, a name returns one, `topic` a craft topic they share.",
    tags={"knowledge"},
)
def skill_lookup(ctx: ToolContext, params: SkillLookupParams) -> Observation:
    return lookup_skill(ctx, params)


class KnowledgeSearchParams(KnowledgeSearchRequest):
    pass


@tool(
    search_knowledge,
    description="Search the installed engines' own documentation: verbatim passages for an option,"
                " keyword or method, each with page, section and version. Quote and cite the "
                "locator; a value it does not return is not documented.",
    tags={"knowledge"},
)
def knowledge_search(ctx: ToolContext, params: KnowledgeSearchParams) -> Observation:
    return search_knowledge(ctx, params)


class CatalogLookupParams(CatalogLookupRequest):
    pass


@tool(
    lookup_catalog,
    description="The lab's catalog by kind: the tool for a job, even one whose engine is not "
    "here (ask before scripting it); published protocols priced here, a starting point; what "
    "a stage renders; a method's sourced values; observables' engine terms; "
    "installed pseudopotentials; force-field residues and termini.",
    tags={"knowledge", "inputsets"},
)
def catalog_lookup(ctx: ToolContext, params: CatalogLookupParams) -> Observation:
    names = shown_by(ctx.config.tool_profile, blinded=ctx.blinded)
    return lookup_catalog(ctx, params, shown_tools=names)
