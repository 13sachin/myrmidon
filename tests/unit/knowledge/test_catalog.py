"""Key spelling belongs to catalog syntax, independently of the engine name."""

import pytest
import yaml
from pydantic import BaseModel, TypeAdapter, ValidationError

from myrmidon.knowledge import catalog
from myrmidon.knowledge.catalog import LayeredStore


@pytest.fixture
def sectioned():
    return catalog.Catalog(engine="unlisted", version="1", sources=[],
                           key_syntax="sectioned", keys={
        "CONTROL/TEMPERATURE": catalog.EngineKey(
            name="TEMPERATURE", section="CONTROL", aliases=["THERMAL TARGET"]),
        "CONTROL/TIMESTEP IONS": catalog.EngineKey(name="TIMESTEP IONS", section="CONTROL"),
    })


@pytest.mark.parametrize("spelling", ["&control/temperature ramp", "CONTROL/TARGET THERMAL"])
def test_sectioned_key_identity_is_canonical(sectioned, spelling):
    assert sectioned.identity(spelling) == "CONTROL/TEMPERATURE"


def test_sectioned_parser_recognises_keyword_word_order(sectioned):
    assert sectioned.parse("&control/ions timestep") is sectioned.keys["CONTROL/TIMESTEP IONS"]


@pytest.mark.parametrize("spelling", ["&OTHER/TEMPERATURE", "&CONTROL/UNKNOWN"])
def test_sectioned_parser_rejects_unknown_keys(sectioned, spelling):
    assert sectioned.parse(spelling) is None


@pytest.mark.parametrize("spelling,valid", [("CONTROL/TEMPERATURE", False),
                                            ("&CONTROL/TEMPERATURE", True)])
def test_written_sectioned_key_requires_section_marker(sectioned, spelling, valid):
    assert (sectioned.parse(spelling, written=True) is not None) is valid


@pytest.fixture
def flat():
    return catalog.Catalog(engine="unlisted", version="1", sources=[], key_syntax="flat",
                           keys={"time_step": catalog.EngineKey(name="time-step")})


@pytest.mark.parametrize("spelling,identity", [(" TIME-STEP ", "time_step"),
                                               ("timestep", "time_step"),
                                               (" Unknown-Key ", "unknown_key")])
def test_flat_key_identity_normalises_spelling(flat, spelling, identity):
    assert flat.identity(spelling) == identity


@pytest.mark.parametrize("spelling,written", [(" TIME-STEP ", False), ("time_step", True)])
def test_flat_parser_accepts_key_spellings(flat, spelling, written):
    assert flat.parse(spelling, written=written) is flat.keys["time_step"]


def test_flat_parser_rejects_an_unknown_key(flat):
    assert flat.parse("unknown") is None


@pytest.fixture
def added_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "CATALOG_DIR", tmp_path)
    (tmp_path / "new-engine-1.2.yaml").write_text(yaml.safe_dump({
        "engine": "new-engine", "version": "1.2", "key_syntax": "flat", "sources": [],
        "keys": {"steps": {"name": "steps"}},
    }))
    catalog.load.cache_clear()
    yield
    catalog.load.cache_clear()


def test_engine_validation_rejects_an_absent_catalog(added_catalog):
    with pytest.raises(ValidationError):
        TypeAdapter(catalog.Engine).validate_python("missing")


class Item(BaseModel):
    id: str
    layer: str | None = None
    scope: str | None = None
    values: dict[str, int] = {}


class Store(LayeredStore[Item]):
    model = Item
    kind = "item"
    dirname = "items"


def test_an_edited_file_is_read_again(tmp_path):
    (tmp_path / "a.yaml").write_text("id: a\nvalues: {nsteps: 1}\n")
    store = Store(builtin_path=tmp_path)
    assert store.get("a").values == {"nsteps": 1}
    (tmp_path / "a.yaml").write_text("id: a\nvalues: {nsteps: 1000}\n")
    assert store.get("a").values == {"nsteps": 1000}


def test_an_item_its_caller_changes_does_not_reach_the_next_caller(tmp_path):
    (tmp_path / "a.yaml").write_text("id: a\nvalues: {nsteps: 1}\n")
    store = Store(builtin_path=tmp_path)
    store.get("a").values["nsteps"] = 99
    assert store.get("a").values == {"nsteps": 1}


# (an mdp key as written, the catalogued entry it reads as, its parameter dictionary key)
@pytest.mark.parametrize("key, entry, identity", [
    ("pull-group1-name", "pull-group1-name", "pull_group1_name"),
    ("pull-group2-name", "pull-group1-name", "pull_group2_name"),
    ("pull-coord1-type", "pull-coord1-type", "pull_coord1_type"),
    ("pull-coord2-k", "pull-coord1-k", "pull_coord2_k"),
    ("pull_coord12_geometry", "pull-coord1-geometry", "pull_coord12_geometry"),
    ("pullcoord12geometry", "pull-coord1-geometry", "pull_coord12_geometry"),
    ("awh2-dim1-force-constant", "awh1-dim1-force-constant", "awh2_dim1_force_constant"),
    ("awh3-dim2-start", "awh1-dim1-start", "awh3_dim2_start"),
    ("pull-ncoords", "pull-ncoords", "pull_ncoords"),
    ("userint2", "userint2", "userint2"),
    ("couple-lambda0", "couple-lambda0", "couple_lambda0"),
    ("rot-k3", "rot-k0", "rot_k3"),
    ("rot-fit-method12", "rot-fit-method0", "rot_fit_method12"),
    ("rot-nstrout", "rot-nstrout", "rot_nstrout"),
    ("iontype2-name", "iontype0-name", "iontype2_name"),
    ("iontype1-in-b", "iontype0-in-B", "iontype1_in_b"),
    ("pull-group0-name", None, "pull_group0_name"),
    ("pull-group2-colour", None, "pull_group2_colour"),
])
def test_indexed_mdp_keys_resolve_to_their_catalogued_entry(key, entry, identity):
    from myrmidon.knowledge.catalog import load

    catalog = load("gromacs")
    found = catalog.get(key)
    assert (found.name if found else None, catalog.identity(key)) == (entry, identity)


# (a CPMD key as an input writes it; what the shipped catalog knows of it). Every section the
# manual documents is indexed; a parsed section's absent keyword is one CPMD does not read;
# a section whose parser was not read is the engine's to validate.
@pytest.mark.parametrize("key, reads", [
    ("&VDW/EMPIRICAL CORRECTION", "known"), ("&PROP/CHARGES", "known"),
    ("&TDDFT/STATES", "known"), ("&LINRES/CONVERGENCE", "known"), ("&RESP/POLAK", "known"),
    ("&PIMD/TROTTER DIMENSION", "known"), ("&ATOMS/CONSTRAINTS", "known"),
    ("&CPMD/TIMESTEPS IONS", "unknown"), ("&VDW/NO SUCH CORRECTION", "unknown"),
    ("&RESP/NO SUCH KEYWORD", "unverified"), ("&EXTE/ANY KEYWORD", "unverified"),
    ("CPMD/MAXSTEP", "unknown"),
])
def test_a_cpmd_key_is_known_unknown_or_left_to_the_engine(key, reads):
    from myrmidon.knowledge.catalog import load

    assert load("cpmd").reads(key, written=True) == reads


# (an mdp key, the GROMACS version this machine runs; what the shipped catalog knows of it).
# Absence is grompp's own word only for the version the catalog was written from.
@pytest.mark.parametrize("key, installed, reads", [
    ("density-guided-simulation-group", "2021.6", "known"),
    ("vdwtype", "2021.6", "known"),
    ("vdw-type", "2021.6", "known"),
    ("vdw_type", "2021.6", "known"),
    ("vdw-shape", "2021.6", "unknown"),
    ("qmmm-cp2k-active", "2021.6", "unknown"),
    ("qmmm-cp2k-active", "2023.3", "unverified"),
    ("qmmm-cp2k-active", None, "unverified"),
])
def test_an_mdp_key_the_catalog_lacks_is_unknown_only_to_its_own_version(key, installed, reads):
    from myrmidon.knowledge.catalog import load

    assert load("gromacs").reads(key, written=True, installed=installed) == reads


# (the query) -> the installed files it keeps: an element as written, a functional, a
# format, part of a filename, every word holding
@pytest.mark.parametrize("query,files", [
    ("Zn", ["Zn_GTH_BLYP_Q12"]),
    ("S", ["S_GTH_PBE"]),
    ("PBE", ["S_GTH_PBE"]),
    ("goedecker BLYP", ["C_CAP_BLYP_KOMIN", "P_GTH_BLYP", "Zn_GTH_BLYP_Q12"]),
    ("Cl numeric", ["Cl_MT_BLYP.psp"]),
    ("semi", ["Mg_MT_BLYP_SEMI.psp"]),
    ("Br", []),
])
def test_catalog_lookup_pseudopotential_lists_installed_species(ctx, query, files):
    from myrmidon.orchestration.catalog import CatalogLookupRequest, lookup_catalog

    found = lookup_catalog(ctx, CatalogLookupRequest(kind="pseudopotential", query=query))
    assert (found.ok, [e["filename"] for e in found.pseudopotentials]) == (True, files)


def test_catalog_lookup_forcefield_dispatches_to_the_engine_adapters(ctx, tmp_path):
    from myrmidon.orchestration.catalog import CatalogLookupRequest, lookup_catalog

    (tmp_path / "top" / "amber99sb-ildn.ff").mkdir(parents=True)
    ctx.engines["gromacs"].data_dir = str(tmp_path / "top")
    listed = lookup_catalog(ctx, CatalogLookupRequest(kind="forcefield"))
    one = lookup_catalog(ctx, CatalogLookupRequest(kind="forcefield", query="amber99sb-ildn"))
    assert (listed.ok, listed.forcefields, one.forcefield, one.unread[0]["file"]) == (
        True, ["amber99sb-ildn"], "amber99sb-ildn", "aminoacids.rtp")
