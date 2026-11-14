"""`knowledge_search` and the documentation corpus behind it.

Why it is a tool: a model with the mdp-options page in reach cites the documentation for
every alternative it names and sets `refcoord-scaling` correctly, and without it does
neither — but the page planted as files costs dozens of reads. The tool is the same
knowledge at three passages a call.
"""


from myrmidon.core.tool import REGISTRY
from myrmidon.knowledge.docs import BUILTIN_DOCS, DocStore


def test_the_shipped_corpus_is_cited_versioned_and_hashed():
    store = DocStore()
    passages = store.all()
    assert len(passages) > 200
    for p in passages:
        assert p.locator.startswith("https://") and p.version and p.section and p.sha256
        assert p.licence  # what lets the text ship, or the reason it is a pointer
    assert (BUILTIN_DOCS / "NOTICE").is_file()
    # one page, one hash: a record cannot come from a page other records did not
    by_page = {}
    for p in passages:
        by_page.setdefault((p.source, p.version, p.page), set()).add(p.sha256)
    assert all(len(hashes) == 1 for hashes in by_page.values())


def test_an_option_asked_by_name_comes_first_and_says_what_it_means():
    store = DocStore()
    found = store.search("refcoord-scaling", installed={"gromacs": "2021.6"})
    assert found and found[0].section == "mdp option refcoord-scaling"
    assert "position restraints" in found[0].text and "com" in found[0].text
    # spelled with an underscore, as an mdp file spells it
    assert store.search("refcoord_scaling")[0].section == "mdp option refcoord-scaling"
    # and a question in words finds the option it is about
    found = store.search("which pressure coupling gives correct volume fluctuations")
    assert any(p.section == "mdp option pcoupl" for p in found)
    assert any("C-rescale" in p.text for p in found)


def test_the_tool_answers_with_the_passage_and_its_citation(ws_ctx):
    obs = REGISTRY.call("knowledge_search", ws_ctx, {"query": "refcoord-scaling"})
    assert (obs.ok, obs.passages[0].section,
            obs.citations[0].startswith("gromacs 2021.6, mdp option refcoord-scaling — https://"),
            bool(obs.provenance_id)) == (True, "mdp option refcoord-scaling", True, True)


def test_the_answer_does_not_repeat_the_passage_it_cites(ws_ctx):
    obs = REGISTRY.call("knowledge_search", ws_ctx, {"query": "refcoord-scaling"})
    assert obs.passages[0].text[:40] not in obs.summary


def test_an_installed_version_the_corpus_lacks_reads_the_nearest_series_and_says_so(ws_ctx):
    """GROMACS 2024.2 installed, the corpus documenting 2021.6: neither a refusal nor a
    pretence."""
    ws_ctx.engines["gromacs"] = ws_ctx.engines["gromacs"].model_copy(
        update={"version": "2024.2"})
    obs = REGISTRY.call("knowledge_search", ws_ctx, {"query": "refcoord-scaling"})
    assert (obs.ok, obs.versions["gromacs"], obs.passages[0].version) == (
        True, "2024.2", "2021.6")


def test_a_query_nothing_documents_finds_nothing(ws_ctx):
    missing = REGISTRY.call("knowledge_search", ws_ctx, {"query": "zzqx frobnicate"})
    assert (missing.ok, missing.passages) == (False, None)


def test_knowledge_search_is_among_the_exposed_tools(ws_ctx):
    from myrmidon.server.mcp_server import exposed_tools

    assert "knowledge_search" in {s.name for s in exposed_tools(ws_ctx)}


def test_bm25_and_alias_expansion_retrieve_tools_cpmd_and_selection_grammars():
    store = DocStore()
    installed = {"gromacs": "2021.6", "cpmd": "4.3"}

    # GROMACS CLI tool pages (gmx mindist, gmx make_ndx)
    mindist = store.search("gmx mindist options per-residue contact", installed=installed)
    assert any(p.section == "gmx mindist" for p in mindist)

    make_ndx = store.search("gmx make_ndx group syntax Protein_Other", installed=installed)
    assert any(p.section == "gmx make_ndx" for p in make_ndx)

    # Selection grammars (MDAnalysis vs make_ndx vs MiMiCPy)
    grammar = store.search("MDAnalysis heavy atoms selection syntax observable_measure",
                           installed=installed)
    assert any("selection grammars" in p.section for p in grammar)
    assert any("not name H*" in p.text for p in grammar)

    # Catalog alias & rename expansion (vdw-type -> vdwtype, nstxtcout -> nstxout-compressed)
    vdw = store.search("vdw-type", installed=installed)
    assert vdw and vdw[0].section == "mdp option vdwtype"
    xtc = store.search("nstxtcout", installed=installed)
    assert any(p.section == "mdp option nstxout-compressed" for p in xtc)

    # CPMD keywords
    nose = store.search("CPMD NOSE thermostat frequency", installed=installed)
    assert any(p.section == "CPMD &CPMD/NOSE" for p in nose)
    overlaps = store.search("MIMIC OVERLAPS", installed=installed)
    assert any(p.section == "CPMD &MIMIC/OVERLAPS" for p in overlaps)




def test_a_source_listed_as_version_free_is_searched_without_its_engine(tmp_path, monkeypatch):
    import json

    from myrmidon.knowledge import docs

    monkeypatch.setattr(docs, "BUILTIN_DOCS", tmp_path)
    (tmp_path / "sources.yaml").write_text(
        "reference:\n  follows_installed: false\nversioned:\n  follows_installed: true\n")
    (tmp_path / "passages.jsonl").write_text("\n".join(json.dumps({
        "source": source, "version": "1.0", "page": "manual", "section": "integration",
        "text": "integration algorithm", "locator": "https://example.org/manual",
    }) for source in ("reference", "versioned")))
    store = docs.DocStore()
    for installed in ({}, {"unrelated": "2.0"}):
        found = store.search("integration", installed=installed)
        assert [p.source for p in found] == ["reference"]
    assert {p.source for p in store.search("integration", installed={"versioned": "1.0"})} == {
        "reference", "versioned"}
