"""The stage tools: an input set applied, a stage prepared and run, its job looked at.

An input set that renders no file is still an input set, and reading it is still a call.

Two of the values the MiMiC tutorial fixes — the cell type and the solute-to-box clearance,
and the QM region's vacuum padding — are arguments a tool takes, not lines in an engine
file. If an input set had nowhere to put a value like that, those numbers would travel in
a skill's prose with no source, no applicability and no version.

`renders: none` says the set states values, and `inputset_apply` without an `output`
resolves them: every value with its origin and its sources, nothing written, and the call in
the ledger like any other.

stage_prepare, one call, on a planted system: what a stage compiles from the mandate.
grompp answers with the -pp it wrote for the same stage (tests/fixtures/gromacs/README.md).

stage_run, one call, on a planted system: what a stage's run books, what the gate refuses,
and the walk through the approved stages. grompp answers with the -pp it wrote for the same
stage (tests/fixtures/gromacs/README.md)."""

import json
import time
from pathlib import Path

import pytest
from tests.conftest import (
    FIXTURES,
    GROMACS_FIXTURES,
    NVT_STAGE,
    REGION,
    RENDERS,
    RESTRAINED,
    _approved,
    _prepared,
    _qmmm,
    _restrained,
    _select_on,
    _study_before_selecting,
    approved_study,
    compiles,
    coupled_study,
    planted_complex,
    prepare_and_run,
    wait_for,
    write_study,
)
from tests.unit.findings_catalog import blocking

from myrmidon.core import mandate as mandates
from myrmidon.core.lineage import stage_files
from myrmidon.core.mandate import read_mandate
from myrmidon.core.simulation import SystemFile, read_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.engines.mimic.cpmd_deck import value_line
from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.execution.simulated import Completed, Failed
from myrmidon.tools.stage import StageRunParams


def test_what_the_researcher_must_supply_is_still_refused(ws_ctx):
    """Resolve-only is not a way around `required_from_user`: which atoms are quantum is
    chemistry, and the gate blocks on it whether or not a file is being written. A value
    that is a fact about the system in hand (the padding) is refused the same way: the
    input set says how to derive it, and carries no other system's number for it."""
    obs = REGISTRY.call(
        "inputset_apply", ws_ctx, {"inputset": "mimic_qm_region"}
    )
    assert not obs.ok
    named = " ".join(w.message for w in blocking(obs))
    assert "selection" in named and "padding_nm" in named

    supplied = REGISTRY.call(
        "inputset_apply", ws_ctx,
        {"inputset": "mimic_qm_region",
         "overrides": {"selections": ["add resname is LIG"], "padding_nm": 0.4}},
    )
    assert supplied.ok, supplied.summary
    assert supplied.origin["selections"] == supplied.origin["padding_nm"] == "user"


def test_inputset_apply_accepts_versioned_id_and_refuses_wrong_version(ws_ctx):
    """A plan step cites an input set as `id@v1` or `inputset:id@v1`; `inputset_apply`
    accepts both and refuses only when the version does not match the installed set."""
    ok = REGISTRY.call("inputset_apply", ws_ctx, {"inputset": "box_qmmm_solute@v2",
                                                  "overrides": {"distance_nm": 1.2}})
    assert ok.ok, ok.summary
    assert ok.inputset == "box_qmmm_solute"

    prefixed = REGISTRY.call("inputset_apply", ws_ctx,
                             {"inputset": "inputset:box_qmmm_solute@v2",
                              "overrides": {"distance_nm": 1.2}})
    assert prefixed.ok, prefixed.summary

    wrong = REGISTRY.call("inputset_apply", ws_ctx, {"inputset": "box_qmmm_solute@v99",
                                                     "overrides": {"distance_nm": 1.2}})
    assert not wrong.ok
    assert [w.id for w in blocking(wrong)] == ["INPUTSET_OTHER_VERSION"]


def test_reused_partition_unread_potential_refuses_render_with_files_retained(
        ws_ctx, pp_potentials, tmp_path, monkeypatch):
    import shutil

    from tests.conftest import REGION, coupled_study

    from myrmidon.tools.stage import InputSetApplyParams, inputset_apply

    library = tmp_path / "potentials"
    shutil.copytree(pp_potentials, library)
    monkeypatch.setenv("PP_LIBRARY_PATH", str(library))
    coupled_study(ws_ctx, [{"name": "prod", "kind": "molecular_dynamics", "regime": "qmmm",
                           "ensemble": "NVE", "steps": 10, "qm_region": REGION}])
    (library / "C_MT_BLYP").write_text("unsupported header")
    result = inputset_apply(ws_ctx, InputSetApplyParams(stage="prod", output="render/prod.inp"))
    assert not result.ok
    assert result.error.code == "QM_PSEUDOPOTENTIAL_UNREAD"
    assert "READER_DATA_UNREAD" in {f.id for f in result.findings}
    assert {a.role for a in result.artifacts} == {"cpmd_input", "provenance"}
    assert all(ws_ctx.workspace.resolve(a.path).is_file() for a in result.artifacts)


@pytest.mark.parametrize("stage,call,switches,holds,breaks", RENDERS)
def test_a_call_that_breaks_a_lock_on_its_stage_is_said(ws_ctx, complex_system, stage, call,
                                                        switches, holds, breaks):
    _approved(ws_ctx, complex_system)
    prepared = _prepared(ws_ctx, complex_system, switches, stage=stage, **call)
    assert ("MANDATE_LOCK_OVERRIDDEN" in {f.id for f in prepared.findings}) is breaks


def test_a_stages_compile_is_recorded_as_that_stages(ws_ctx, complex_system):
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, complex_system, "none", stage="production")
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "inputset_apply"][-1]
    assert "stage:production" in event.knowledge_refs


@pytest.mark.parametrize("restraints,switches,define,held,generated", RESTRAINED)
def test_a_stage_holds_exactly_the_atoms_its_restraints_ask(ws_ctx, complex_system, restraints,
                                                            switches, define, held, generated):
    prepared = _restrained(ws_ctx, complex_system, restraints, switches)
    record = json.loads(ws_ctx.workspace.resolve(prepared.files["tpr"] + ".myrmidon.json")
                        .read_text())
    assert (prepared.values["mdp"]["define"], record["layout"], record["restraints"],
            record["restrained_atoms"]) == (define, "verified", "exact", held)


@pytest.mark.parametrize("restraints,switches,define,held,generated", RESTRAINED)
def test_a_topology_is_derived_for_restraints_no_switch_holds(ws_ctx, complex_system,
                                                              restraints, switches, define,
                                                              held, generated):
    prepared = _restrained(ws_ctx, complex_system, restraints, switches)
    assert ({"topology", "itp"} <= {a.role for a in prepared.artifacts}) is generated


#: a coupled study's stages: a minimisation, a check, a heating ramp and production
COUPLED = [
    {"name": "anneal", "kind": "energy_minimization", "regime": "qmmm", "steps": 300,
     "temperature_k": 300, "qm_region": REGION},
    {"name": "nve_check", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
     "steps": 1000, "starts_from": "anneal", "qm_region": REGION},
    {"name": "heat", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
     "steps": 1500,
     "starts_from": "anneal", "temperature_k": {"to_k": 300, "start_k": 3.4},
     "qm_region": REGION},
    {"name": "production", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
     "steps": 5000, "temperature_k": 300, "qm_region": REGION}]


@pytest.mark.parametrize("stage", [s["name"] for s in COUPLED])
def test_a_coupled_stage_is_prepared_in_one_call_from_the_mandate_alone(ws_ctx, stage):
    """A complete run input and its compiled MM half; the charge and spin are the stage's."""
    from myrmidon.engines.mimic.cpmd_deck import keyword_value
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd

    coupled_study(ws_ctx, COUPLED)
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage})
    ws = ws_ctx.workspace
    sections = parse_cpmd(ws.resolve(obs.files["cpmd_input"]).read_text())
    sidecar = json.loads(ws.resolve(obs.files["cpmd_input"] + ".myrmidon.json").read_text())
    assert ({"cpmd_input", "mdp", "tpr"} <= set(obs.files),
            any(line.startswith("*C_MT") for line in sections["ATOMS"]),
            keyword_value(sections, "&MIMIC/BOX") is not None,
            keyword_value(sections, "&SYSTEM/CHARGE"),
            (sidecar["charge"], sidecar["multiplicity"], sidecar["stage"])) == (
        True, True, True, "0", (0, 1, stage))


def test_a_qm_part_stated_without_a_preset_prepares_its_coupled_stage(ws_ctx):
    from myrmidon.engines.mimic.cpmd_deck import keyword_value
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd

    qm = {"functional": "GGA_XC_BLYP",
          "pseudopotential_species": {"H": "H_MT_BLYP", "C": "C_MT_BLYP", "O": "O_MT_BLYP"},
          "pseudopotential_lmax": {"H": "S", "C": "P", "O": "P"}, "cutoff_ry": 80}
    coupled_study(ws_ctx, COUPLED, hamiltonian={"mm": "amber", "qm": qm})
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production"})
    assert obs.ok, obs.summary
    sections = parse_cpmd(ws_ctx.workspace.resolve(obs.files["cpmd_input"]).read_text())
    assert (keyword_value(sections, "&DFT/FUNCTIONAL"), keyword_value(sections, "&SYSTEM/CUTOFF"),
            keyword_value(sections, "&CPMD/TIMESTEP")) == ("GGA_XC_BLYP", "80", "10")


def test_a_coupled_input_the_harness_wrote_is_no_edit_by_hand(ws_ctx):
    from myrmidon.engines.file_origin import edit_findings

    coupled_study(ws_ctx, COUPLED)
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production"})
    assert edit_findings(ws_ctx, obs.files["cpmd_input"]) == []


def test_a_coupled_mandate_holds_the_selections_files_as_its_system(ws_ctx):
    coupled_study(ws_ctx, COUPLED)
    assert {f.kind for f in read_protocol(ws_ctx.workspace).system.files} >= {
        "cpmd_input", "index", "qm_selection"}


def test_a_fit_stage_with_no_dataset_waits_for_its_stride(fitting):
    assert REGISTRY.call("stage_prepare", fitting, {"stage": "fit"}).error.code \
        == "INPUTSET_REQUIRED_PARAM_MISSING"


def test_a_fit_stage_compiles_the_stride_it_is_given(fitting):
    from myrmidon.engines.mimic.fm import parse_fminput

    given = REGISTRY.call("stage_prepare", fitting, {
        "stage": "fit", "overrides": {"stride": "[0,10,1]"}})
    assert parse_fminput(fitting.workspace.resolve(given.files["fm_input"]))["stride"] \
        == "[0,10,1]"


def test_a_fit_stage_compiles_over_every_frame_of_the_collected_dataset(collected):
    from myrmidon.engines.mimic.fm import parse_fminput

    fit = REGISTRY.call("stage_prepare", collected, {"stage": "fit"})
    written = parse_fminput(collected.workspace.resolve(fit.files["fm_input"]))
    assert (written["stride"], written["qm_total_charge"]) == ("[0,3,1]", "-1")


def test_a_fit_stage_says_where_its_stride_was_read(collected):
    fit = REGISTRY.call("stage_prepare", collected, {"stage": "fit"})
    sidecar = json.loads(collected.workspace.resolve(fit.files["fm_input"] + ".myrmidon.json")
                         .read_text())
    assert (sidecar["stage"], sidecar["origin"]["stride"]) == ("fit", "system:reference_dataset")


def test_a_fit_over_few_snapshots_is_said(collected):
    fit = REGISTRY.call("stage_prepare", collected, {"stage": "fit"})
    assert "FM_FEW_SNAPSHOTS" in {f.id for f in fit.findings}


def test_a_staged_run_input_is_rendered_from_its_stages_template(ws_ctx):
    """A coupled run input is compiled from its stage's template onto what the QM selection
    wrote: the decision for that stage reads it, and no other stage's."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.lineage import lineage

    coupled_study(ws_ctx, [{"name": "reference", "kind": "single_point_calculation",
                            "regime": "qmmm",
                            "qm_region": REGION}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "reference"})
    assert prepared.ok, prepared.summary
    ws = ws_ctx.workspace
    run_input = ArtifactRef.from_path(ws.resolve(prepared.files["cpmd_input"]), "cpmd_input",
                                      root=ws.root)
    assert lineage(ws).rendered_from(run_input.path, run_input.sha256).startswith(
        "cpmd.single_point_calculation@v")


def _spin_study(ws_ctx, charge, multiplicity, locks):
    """A coupled stage of acetone stating this charge and spin, under the researcher's locks."""
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [{"name": "run", "kind": "molecular_dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 50, "qm_region": {
                                "components": ["solute"], "charge": charge,
                                "multiplicity": multiplicity}}],
                  decisions_yours=[{"said": "the researcher's", "locks": locks}] if locks
                  else [])
    return REGISTRY.call("stage_prepare", ws_ctx, {"stage": "run"})


# (total charge, multiplicity, MULTIPLICITY written, LSD written, the researcher's lock).
# CPMD accepts MULTIPLICITY only in a spin-polarised run, so a closed shell omits it, and the
# confirmed value still travels in the sidecar the run gate reads. A charge the neutral
# acetone does not carry runs on a decision that locks the charge, in any of its forms.
SPIN = [(-1, 1, None, False, {"run.qm_region.charge": -1}),
        (-1, 1, None, False, {"*.qm_region.charge": -1}),
        (0, 2, "2", True, {})]


@pytest.mark.parametrize("charge,multiplicity,written,lsd,locks", SPIN)
def test_a_stage_writes_the_charge_and_the_spin_cpmd_will_accept(ws_ctx, charge, multiplicity,
                                                                 written, lsd, locks):
    import json

    obs = _spin_study(ws_ctx, charge, multiplicity, locks)
    assert obs.ok, obs.summary
    out = obs.files["cpmd_input"]
    sections = parse_cpmd((ws_ctx.workspace.root / out).read_text())
    meta = json.loads((ws_ctx.workspace.root / (out + ".myrmidon.json")).read_text())
    assert (value_line(sections, "SYSTEM", "CHARGE"),
            value_line(sections, "SYSTEM", "MULTIPLICITY"),
            any(line.strip() == "LSD" for line in sections["CPMD"]),
            (meta["charge"], meta["multiplicity"])) == (
        str(charge), written, lsd, (charge, multiplicity))


# the researcher's locks that leave a charge the region does not carry unsettled: none, or a
# lock on the region that states no charge
@pytest.mark.parametrize("locks", [{}, {"run.qm_region": {"multiplicity": 1}}])
def test_a_charge_the_region_does_not_carry_stops_the_stage_until_it_is_locked(ws_ctx, locks):
    assert _spin_study(ws_ctx, -1, 1, locks).error.code == "QM_CHARGE_DISAGREES"


def test_a_stated_multiplicity_the_regions_electrons_cannot_have_is_said(ws_ctx):
    prepared = _spin_study(ws_ctx, 0, 2, {})
    assert "QM_MULTIPLICITY_PARITY" in {f.id for f in prepared.findings}


def _method_table(ctx, spec):
    from myrmidon.engines.mimic.partition_prepare import region_settings

    table = ctx.workspace.root / "current_pp_info.dat"
    table.write_text(region_settings(ctx, spec, spec.stages[0]).pp_table)
    return ctx.workspace.relpath(table)


def test_a_stage_reads_the_region_selected_for_it(ws_ctx):
    """Two selections a mandate holds, each read by the stage it was made for."""
    from myrmidon.engines.inputs import system_file
    from myrmidon.tools.qmmm import DatasetCollectParams

    call, mandates = _study_before_selecting(ws_ctx, [_qmmm("one"), _qmmm("two", starts_from="")])
    from myrmidon.core.simulation import SimulationSpec

    planned = SimulationSpec.model_validate({"hamiltonian": call["hamiltonian"],
                                             "stages": call["stages"]})
    pp_info = _method_table(ws_ctx, planned)
    gro = "01_input/acetone_equilibrated.gro"
    assert not REGISTRY.call("qm_region", ws_ctx, {
        "topology": "01_input/acetone_equilibrated.top", "coords": gro, "padding_nm": 0.4,
        "components": ["cofactor"]}).ok  # no part of this system
    one = _select_on(ws_ctx, gro, stage="one", selections=[], components=["ligand", "ACT"],
                     pp_info=pp_info)
    recorded = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "qm_region"][-1]
    assert recorded.params["components"] == ["ligand", "ACT"]
    selection = next(a for a in recorded.outputs if a.role == "qm_selection")
    assert ws_ctx.workspace.resolve(selection.path).read_text().splitlines() == [
        "add id >= 1 and id <= 10"]  # by its atoms, each once
    assert one.qm_atoms == 10
    two = _select_on(ws_ctx, gro, stage="two", pp_info=pp_info,
                     selections=["add resname is ACT", "add resid is 2"])
    picks = {name: {a.role: a.path for a in obs.artifacts}
             for name, obs in (("one", one), ("two", two))}
    call["system_files"] += [{"path": picks[n]["qm_selection"], "kind": "qm_selection"}
                             for n in picks]
    written = write_study(ws_ctx, call)
    assert written.ok, written.summary
    held = read_mandate(ws_ctx.workspace)
    mandates.record_approval(ws_ctx.workspace, held, approver="researcher", via="terminal")
    for name in picks:
        prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": name})
        assert prepared.ok, prepared.summary
        assert system_file(ws_ctx, read_protocol(ws_ctx.workspace), "cpmd_input",
                           name) == picks[name]["cpmd_input"]
        collecting = DatasetCollectParams(stage=name).sized(ws_ctx)
        assert collecting.selection == picks[name]["qm_selection"]


def test_the_harness_partitions_a_region_from_what_its_stage_states(ws_ctx):
    """No selection before the mandate: the region's unstated charge is its atoms' topology
    charge, proposed with that source, never a silent default; preparing the first coupled
    stage partitions the region from its components, as a qm_region call of its own, and a
    stage restarting it reads that partition."""
    from tests.conftest import prepqm_answers

    call, mandates = _study_before_selecting(ws_ctx, [
        _qmmm("first", qm_region={"components": ["solute"]}),
        _qmmm("second", qm_region={"components": ["ligand"]})])  # the manifest's group
    written = write_study(ws_ctx, call)
    assert written.ok and written.status == "ready", written.summary
    held = mandates.read_mandate(ws_ctx.workspace)
    from myrmidon.core.evidence import study_decisions

    assert read_protocol(ws_ctx.workspace).stage("first").qm_region.charge == 0
    assert {"first.qm_region.charge", "second.qm_region.charge"} <= {
        d.subject for _, d in study_decisions(ws_ctx.workspace.ledger.events())
        if d.by == "default"}
    mandates.record_approval(ws_ctx.workspace, held, approver="researcher", via="terminal")
    prepqm_answers(ws_ctx.process, "ids_table")
    for name in ("first", "second"):
        prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": name})
        assert prepared.ok, prepared.summary
        if name == "first":  # what the partition holds, for the agent to review
            assert (prepared.partition["qm_atoms"], prepared.partition["declared_charge"]) \
                == (10, 0)
    partitions = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "qm_region"]
    assert [ws_ctx.workspace.resolve(next(a.path for a in p.outputs
            if a.role == "qm_selection")).read_text().splitlines() for p in partitions] == [
                ["add id >= 1 and id <= 10"]]


# (the stage's stated multiplicity, what preparing it says)
LEFT_OPEN = [(None, "QM_REGION_OPEN"), (1, None)]


@pytest.mark.parametrize("multiplicity,code", LEFT_OPEN)
def test_chemistry_a_later_selection_leaves_open_stops_the_stage_until_it_is_settled(
        ws_ctx, multiplicity, code):
    """An explicitly unresolved provenance record is consumed by stage preparation."""
    from tests.conftest import REGION

    region = {**REGION, **({"multiplicity": multiplicity} if multiplicity else {})}
    call, mandates = _study_before_selecting(ws_ctx, [_qmmm("first", qm_region=region)])
    written = write_study(ws_ctx, call)
    assert written.ok, written.summary
    mandates.record_approval(ws_ctx.workspace, mandates.read_mandate(ws_ctx.workspace),
                             approver="researcher", via="terminal")
    selected = _select_on(ws_ctx, "01_input/acetone_equilibrated.gro",
                          pp_info=_method_table(ws_ctx, read_protocol(ws_ctx.workspace)))
    side = ws_ctx.workspace.resolve(next(a.path for a in selected.artifacts
                                        if a.role == "provenance"))
    # Decision input fixture: no claim that the engine derived an unresolved spin.
    side.write_text(json.dumps({**json.loads(side.read_text()), "multiplicity": None,
                               "spin_why": "the supplied chemistry record leaves spin open"}))
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import new_event_id

    original = ws_ctx.workspace.ledger.get(selected.provenance_id)
    ws_ctx.workspace.ledger.append(original.model_copy(update={"event_id": new_event_id(),
        "outputs": [ArtifactRef.from_path(side, "provenance", root=ws_ctx.workspace.root)
                    if ref.role == "provenance" else ref for ref in original.outputs]}))
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert prepared.ok is (code is None), prepared.summary
    assert (prepared.error.code if prepared.error else None) == code


def test_a_fit_stage_renders_the_fits_input_and_its_classical_reruns(fit_ready):
    prepared = REGISTRY.call("stage_prepare", fit_ready, {"stage": "fit",
                                                          "overrides": {"stride": "[0,3,1]"}})
    assert set(prepared.files) == {"fm_input", "mdp"}


def test_preparation_records_the_derived_index_and_both_source_hashes(ws_ctx):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import latest_outputs

    coupled_study(ws_ctx, [{"name": "production", "kind": "molecular_dynamics",
                            "regime": "qmmm", "ensemble": "NVE", "steps": 10,
                            "qm_region": REGION}])
    ws = ws_ctx.workspace
    _select_on(ws_ctx, "01_input/acetone_equilibrated.gro",
               pp_info=_method_table(ws_ctx, read_protocol(ws)))
    own = ws.stage("input") / "own.ndx"
    own.write_text("[ Custom ]\n1 2\n")
    region = ws.resolve(latest_outputs(ws, "qm_region")["index"])
    from myrmidon.core.simulation import write_protocol

    spec = read_protocol(ws)
    spec.system.files = [f for f in spec.system.files if f.kind != "index"]
    spec.system.files.append(SystemFile(path=ws.relpath(own), kind="index"))
    write_protocol(ws, spec)
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production"})
    assert prepared.ok, prepared.summary
    event = [ev for ev in ws.ledger.events() if ev.tool == "stage_prepare"][-1]
    made = next(a for a in event.outputs if a.role == "index")
    assert (made.sha256, {(a.path, a.sha256) for a in event.inputs if a.role == "index"}) == (
        sha256_file(ws.resolve(made.path)),
        {(ws.relpath(p), sha256_file(p)) for p in (own, region)})


def test_preparation_refuses_a_skewed_starting_structure(ws_ctx):
    coupled_study(ws_ctx, [{"name": "production", "kind": "molecular_dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 10, "qm_region": REGION}])
    ws = ws_ctx.workspace
    source = ws.resolve(next(f.path for f in read_protocol(ws).system.files
                             if f.kind == "structure"))
    structure = source.with_name("skewed.gro")
    structure.write_text("\n".join([*source.read_text().splitlines()[:-1],
                                    "3 3 3 0 0 0 0 1 1"]) + "\n")
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production",
                                                "structure": ws.relpath(structure)})
    assert obs.error.code == "QMMM_BOX_NOT_RECTANGULAR"


def test_stage_preparation_records_the_mandate_and_protocol_it_compiled_under(
        ws_ctx, complex_system):
    _approved(ws_ctx, complex_system)
    prepared = _prepared(ws_ctx, complex_system, 'none', stage='production')
    event = ws_ctx.workspace.ledger.get(prepared.provenance_id)
    under = mandates.prepared_under(ws_ctx.workspace)
    # production states its sampling: an observable over it changes nothing it compiles
    REGISTRY.call("protocol_write", ws_ctx, {"observables": {"energy": {
        "property": "potential_energy", "over": "production"}}})
    assert (event.result.stage, event.result.mandate_digest,
            mandates.prepared_under(ws_ctx.workspace)) == ('production', under, under)


def test_stage_preparation_records_generated_partition_inputs(ws_ctx):
    from tests.conftest import prepqm_answers

    call, _ = _study_before_selecting(ws_ctx, [
        _qmmm("first", qm_region={"components": ["solute"]})])
    write_study(ws_ctx, call)
    prepqm_answers(ws_ctx.process, "ids_table")
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    partition = next(e for e in ws_ctx.workspace.ledger.events() if e.tool == "qm_region")
    table = next(i for i in partition.inputs if i.path.endswith("pp_info.dat"))
    event = ws_ctx.workspace.ledger.get(prepared.provenance_id)
    assert table.sha256 in {a.sha256 for a in event.outputs}


def test_unpartitioned_stage_waits_for_its_predecessors_coordinates(ws_ctx):
    call, _ = _study_before_selecting(ws_ctx, [
        {"name": "relax", "kind": "energy_minimization", "steps": 100},
        _qmmm("coupled", qm_region={"components": ["solute"]})])
    written = write_study(ws_ctx, call)
    assert written.ok
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "coupled"})
    assert not prepared.ok
    assert prepared.error.code == "STAGE_RUN_INPUT_LATER"


def test_fragmented_instantiated_moleculetype_blocks_stage_prepare(ws_ctx, complex_system,
                                                                     monkeypatch):
    from myrmidon.analysis import selection
    from myrmidon.core.validation import Precondition

    _approved(ws_ctx, complex_system)
    held = selection.protocol_manifest

    def fragmented(ctx, mandate):
        made = held(ctx, mandate)
        apart = Precondition(id="TOPOLOGY_MOLECULE_FRAGMENTED", message="LIG: 2 pieces")
        return made.model_copy(update={"findings": [*made.findings, apart]})

    monkeypatch.setattr(selection, "protocol_manifest", fragmented)
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {
        "structure": complex_system["structure"], "topology": complex_system["topology"],
        "stage": "nvt"})
    assert (prepared.ok, prepared.error.code) == (False, "TOPOLOGY_MOLECULE_FRAGMENTED")


def test_a_failed_partition_reaches_stage_prepare_with_its_cause(ws_ctx):
    """prepqm stopping on a topology it cannot read (tests/fixtures/mimicpy/README.md): the
    stage's refusal carries its code and own last error line, names the log it printed kept
    in the stage, and leaves the system's manifest as it was."""
    from tests.conftest import MIMICPY_FIXTURES

    from myrmidon.core.manifest import manifest_location

    call, _ = _study_before_selecting(ws_ctx, [
        _qmmm("first", qm_region={"components": ["solute"]})])
    write_study(ws_ctx, call)
    held = manifest_location(ws_ctx.workspace,
                             ws_ctx.workspace.resolve("01_input/acetone_equilibrated.top"))
    before = held.read_bytes()
    ws_ctx.process.answer(
        "mimicpy", "prepqm", returncode=1,
        stdout=(MIMICPY_FIXTURES / "prepqm_insertion_code.out").read_text(),
        stderr=(MIMICPY_FIXTURES / "prepqm_insertion_code.err").read_text())
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert (prepared.ok, prepared.error.code, prepared.error.message) == (
        False, "MIMICPY_PREPQM_FAILED",
        "ValueError: invalid literal for int() with base 10: '184A'")
    log = ws_ctx.workspace.resolve(prepared.log)
    assert log.parent == ws_ctx.workspace.stage("first") and "184A" in log.read_text()
    assert held.read_bytes() == before


def test_a_compiled_seed_is_prepared_without_rendering_or_compiling(ws_ctx):
    from pathlib import Path

    from myrmidon.core.mandate import record_approval

    ws = ws_ctx.workspace
    fixtures = Path(__file__).parents[2] / "fixtures" / "cpmd"
    for suffix in ("inp", "tpr"):
        (ws.root / f"source.{suffix}").write_bytes((fixtures / f"native_state.{suffix}")
                                                  .read_bytes())
    written = write_study(ws_ctx, {
        "question": "run supplied input", "ceiling_core_h": 2, "stages": [{
            "name": "supplied", "kind": "task", "regime": "qmmm", "seed": {"files": [
                {"source": "source.inp", "destination": "input.inp", "role": "cpmd_input"},
                {"source": "source.tpr", "destination": "run.tpr", "role": "tpr"}]}}]})
    assert written.ok, written.summary
    record_approval(ws, read_mandate(ws), approver="researcher", via="terminal")
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "supplied"})
    assert obs.ok, obs.summary
    coverage = next(f.details for f in obs.findings if f.id == "SEED_SCIENCE_UNVERIFIED")
    assert (obs.result.stage, coverage["science"],
            ws.resolve(obs.files["cpmd_input"]).read_bytes()) == (
        "supplied", "unverified", (ws.root / "source.inp").read_bytes())
    assert not any(event.tool in {"grompp", "qm_region", "inputset_apply"}
                   for event in ws.ledger.events())
    refused = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "supplied",
                                                      "structure": "source.inp"})
    assert refused.error.code == "SEED_SYSTEM_COMPILED"


#: what a caller sets on a coupled stage beyond its template: a dispersion block, an &ATOMS
#: constraint, local thermostats, and spin polarisation on a singlet (broken symmetry)
BEYOND_TEMPLATE = {
    "&VDW/EMPIRICAL CORRECTION": "VDW PARAMETERS\nALL DFT-D2",
    "&ATOMS/CONSTRAINTS": "FIX ATOMS\n1\n1",
    "&CPMD/NOSE IONS LOCAL": "1\n300. 3000. 1 10",
    "&CPMD/LSD": True,
}


def test_a_coupled_stage_writes_every_block_its_caller_sets(ws_ctx):
    from myrmidon.engines.mimic.cpmd_deck import atoms_species, keyword_value

    coupled_study(ws_ctx, [{"name": "run", "kind": "molecular_dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 50, "qm_region": {
                                "components": ["solute"], "charge": 0, "multiplicity": 1}}])
    system = parse_cpmd(ws_ctx.workspace.resolve(next(
        f.path for f in read_protocol(ws_ctx.workspace).system.files
        if f.kind == "cpmd_input")).read_text())
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "run",
                                                       "overrides": BEYOND_TEMPLATE})
    assert prepared.ok, prepared.summary
    sections = parse_cpmd(ws_ctx.workspace.resolve(prepared.files["cpmd_input"]).read_text())
    assert ({key: keyword_value(sections, key) for key in BEYOND_TEMPLATE},
            keyword_value(sections, "&SYSTEM/MULTIPLICITY"), atoms_species(sections)) == (
        {**BEYOND_TEMPLATE, "&CPMD/LSD": "True"}, "1", atoms_species(system))


#: a geometry optimisation no stage template states, as the researcher writes it: its own
#: species, no &MIMIC (the partition writes both)
OPTIMISATION = """&CPMD
 MIMIC
 OPTIMIZE GEOMETRY XYZ
 CONVERGENCE GEOMETRY
  1.0E-4
 LSD
&END
&DFT
 FUNCTIONAL BLYP
&END
&SYSTEM
 CUTOFF
  70.
&END
&ATOMS
*C_SG_BLYP.psp
 LMAX=P
 1
 0. 0. 0.
&END
"""


def test_a_seeded_coupled_task_is_partitioned_and_compiled(ws_ctx):
    from myrmidon.engines.mimic.cpmd_deck import atoms_species, keyword_value, section_blocks

    ws = ws_ctx.workspace
    (ws.root / "optimise.inp").write_text(OPTIMISATION)
    (ws.root / "plumed.dat").write_text("DISTANCE ATOMS=1,2 LABEL=d\n")
    coupled_study(ws_ctx, [{
        "name": "opt", "kind": "task", "regime": "qmmm",
        "qm_region": {"components": ["solute"], "charge": 0, "multiplicity": 1},
        "seed": {"files": [
            {"source": "optimise.inp", "destination": "optimise.inp", "role": "cpmd_input"},
            {"source": "plumed.dat", "destination": "plumed.dat", "role": "companion"}]}}])
    system = parse_cpmd(ws.resolve(next(f.path for f in read_protocol(ws).system.files
                                        if f.kind == "cpmd_input")).read_text())
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "opt", "overrides": {
        "&SYSTEM/CUTOFF": "80."}})
    assert prepared.ok, prepared.summary
    sections = parse_cpmd(ws.resolve(prepared.files["cpmd_input"]).read_text())
    companion = next(a for a in prepared.artifacts if a.role == "companion:plumed.dat")
    assert ({key: keyword_value(sections, key) for key in (
        "&CPMD/OPTIMIZE GEOMETRY XYZ", "&CPMD/LSD", "&SYSTEM/CUTOFF", "&MIMIC/PATHS")},
        [b.lines for b in section_blocks(sections, "CPMD") if b.keyword in ("MIMIC", "LSD")],
        atoms_species(sections), "SEED_SPECIES_FROM_PARTITION" in {f.id for f in
                                                                   prepared.findings},
        sorted(prepared.files), ws.resolve(companion.path).read_text(),
    ) == ({"&CPMD/OPTIMIZE GEOMETRY XYZ": "True", "&CPMD/LSD": "True", "&SYSTEM/CUTOFF": "80.",
           "&MIMIC/PATHS": keyword_value(system, "&MIMIC/PATHS")},
          [(" LSD",), (" MIMIC",)], atoms_species(system), True,
          ["cpmd_input", "mdp", "provenance", "tpr"], "DISTANCE ATOMS=1,2 LABEL=d\n")


def test_a_classical_task_no_template_states_runs_its_seed_through_grompp(ws_ctx,
                                                                         complex_system):
    """A normal-mode analysis: the researcher's mdp, the caller's override, grompp's run
    input, the gate holding it as any rendered file."""
    (ws_ctx.workspace.root / "nm.mdp").write_text(
        "; normal modes\nintegrator = nm\nnsteps = 0\ncutoff-scheme = Verlet\n")
    _approved(ws_ctx, complex_system, stages=[{"name": "modes", "kind": "task", "seed": {
        "files": [{"source": "nm.mdp", "destination": "nm.mdp", "role": "mdp"}]}}], locks=[])
    prepared = _prepared(ws_ctx, complex_system, "none", stage="modes",
                         overrides={"rvdw": 1.2})
    assert ({k: prepared.values["mdp"].get(k) for k in ("integrator", "nsteps", "rvdw")},
            sorted(prepared.files)) == ({"integrator": "nm", "nsteps": "0", "rvdw": 1.2},
                                        ["mdp", "provenance", "tpr"])


# (the walltime the call states; the refusal, None when the task is submitted with its
# companion in the run directory): a task no template prices runs for the time it is given
@pytest.mark.parametrize("walltime, code", [(None, "STAGE_WALLTIME_REQUIRED"), (30, None)])
def test_a_seeded_task_runs_with_its_companion_for_the_time_it_is_given(ws_ctx, complex_system,
                                                                        walltime, code):
    from pathlib import Path

    ws = ws_ctx.workspace
    (ws.root / "nm.mdp").write_text("integrator = nm\nnsteps = 0\n")
    (ws.root / "ref.ndx").write_text("[ Ref ]\n1 2 3\n")
    _approved(ws_ctx, complex_system, stages=[{"name": "modes", "kind": "task", "seed": {
        "files": [{"source": "nm.mdp", "destination": "nm.mdp", "role": "mdp"},
                  {"source": "ref.ndx", "destination": "ref.ndx", "role": "companion"}]}}],
        locks=[])
    _prepared(ws_ctx, complex_system, "none", stage="modes")
    run = REGISTRY.call("stage_run", ws_ctx, {"stage": "modes", "walltime_min": walltime})
    placed = [a for a in run.artifacts if a.role == "companion:ref.ndx"]
    assert ((run.error.code if run.error else None),
            [Path(ws.resolve(a.path)).read_text() for a in placed]) == (
        code, [] if code else ["[ Ref ]\n1 2 3\n"])


# the rows compiled on the approved system (a structure outside it is refused anyway)
@pytest.mark.parametrize("stage,call,switches,holds,breaks", RENDERS[1:])
def test_a_run_input_that_breaks_a_lock_is_refused_at_submission(ws_ctx, complex_system, stage,
                                                                 call, switches, holds, breaks):
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, complex_system, switches, stage=stage, **call)
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": stage, "preview": True})
    ids = [w.id for w in blocking(obs)]
    assert (ids == ["MANDATE_DECISION"], ids in ([], ["MANDATE_DECISION"])) == (breaks, True)


@pytest.mark.parametrize("restraints,switches,define,held,generated", RESTRAINED)
def test_a_stage_restrained_as_asked_passes_the_gate(ws_ctx, complex_system, restraints,
                                                     switches, define, held, generated):
    _restrained(ws_ctx, complex_system, restraints, switches)
    preview = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    assert [w.id for w in blocking(preview)] == []


def test_a_stage_file_edited_by_hand_is_still_held_to_its_stage(ws_ctx, complex_system):
    import re

    _approved(ws_ctx, complex_system)
    path = _prepared(ws_ctx, complex_system, "none", stage="production").files["mdp"]
    short = re.sub(r"(?m)^nsteps\s*=.*$", "nsteps = 125000",
                   ws_ctx.workspace.resolve(path).read_text())
    assert REGISTRY.call("file_write", ws_ctx, {"path": path, "content": short}).ok
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "production", "preview": True})
    assert {w.id for w in blocking(obs)} == {"MANDATE_DECISION"}


# (the stage run, the switches its mdp turns on, the paces this machine measured, the ranks
# the call books, the walltime booked on one exclusive 48-core node). A minimisation books the
# template's walltime; dynamics its length at the measured pace scaled to the system, else at
# the plausible pace, with a margin, in the scheduler's 5-min steps.
PACE = {"engine": "gromacs", "atoms": 4, "cores": 48, "ns_per_day": 10.0}

SIZINGS = [
    ("em", "none", [], 5),
    ("nvt", "posres_posres_lig", [], 10),  # unmeasured: the plausible pace is a floor
    ("nvt", "posres_posres_lig", [PACE], 25),
    ("nvt", "posres_posres_lig", [{**PACE, "atoms": 8}], 15),  # measured on twice the atoms
]


@pytest.mark.parametrize("stage,switches,paces,minutes", SIZINGS)
def test_a_run_books_the_walltime_its_length_needs_at_the_measured_pace(
        ws_ctx, complex_system, stage, switches, paces, minutes):
    from myrmidon.execution.pace import Pace, record_pace

    compute = ws_ctx.config.compute
    compute.cores_per_node, compute.node_exclusive = 48, True
    for pace in paces:
        record_pace(ws_ctx.config.studies_root, Pace(**pace, where="measured"))
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, complex_system, switches, stage=stage)
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": stage, "preview": True})
    assert (obs.ok, obs.walltime_min) == (True, minutes), obs.summary


def test_a_run_with_its_ranks_unset_fills_the_node(ws_ctx, complex_system):
    ws_ctx.config.compute.cores_per_node, ws_ctx.config.compute.node_exclusive = 48, True
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, complex_system, "posres_posres_lig", stage="nvt")
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    assert event.params["cores"] == 48


@pytest.fixture
def md_prepared(ws_ctx):
    coupled_study(ws_ctx, [{"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT",
                            "temperature_k": 300, "steps": 100}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"})
    assert prepared.ok, prepared.summary
    return prepared


def test_a_run_on_a_structure_outside_the_system_is_refused(ws_ctx, md_prepared):
    other = ws_ctx.workspace.stage("elsewhere") / "other.gro"
    other.write_text((FIXTURES / "acetone" / "acetone_alone.gro").read_text())
    foreign = REGISTRY.call("stage_run", ws_ctx, {"stage": "md", "inputs": {
        "structure": ws_ctx.workspace.relpath(other)}})
    assert foreign.error.code == "MANDATE_SYSTEM"


#: a real mdrun log of a run that blew up at its first step
CRASHED = FIXTURES / "gromacs" / "mdrun_settle_crash.log"


def _wait(ctx, job_id, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = REGISTRY.call("job_status", ctx, {"job_id": job_id})
        if st.state in ("COMPLETED", "FAILED", "CANCELLED"):
            return st
        time.sleep(0.1)
    raise AssertionError("mimic job never finished")


def test_a_restarted_segment_hashes_the_restart_it_stages(ws_ctx):
    """What the node reads of a continued stage includes the restart staged into its directory,
    found in the ledger: an edit to the staged copy while the job waits is seen at collection."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.execution.jobs import existing_jobstore

    region = {"regime": "qmmm", "ensemble": "NVE", "steps": 5, "qm_region": REGION}
    coupled_study(ws_ctx, [{"name": "first", "kind": "molecular_dynamics", **region},
                           {"name": "second", "kind": "molecular_dynamics", **region}])
    for name in ("first", "second"):
        assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": name}).ok
    first = REGISTRY.call("stage_run", ws_ctx, {"stage": "first"})
    assert first.ok, first.summary
    _wait(ws_ctx, first.job_id)
    second = REGISTRY.call("stage_run", ws_ctx, {"stage": "second"})
    assert second.ok, second.summary
    spec = existing_jobstore(ws_ctx.workspace).get(second.job_id).spec
    assert any(p.endswith("RESTART") for p in spec.receipt_inputs), spec.receipt_inputs


MD = {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
      "steps": 100}


def _ran(ctx, stage, prepare=None, **run):
    """A stage prepared and run to its end: its submission."""
    from tests.conftest import wait_for

    _, submitted = prepare_and_run(ctx, stage, prepare, **run)
    done = wait_for(ctx, submitted.job_id)
    assert done.ok, done.summary
    return submitted


def _left(ctx, stage, role="structure"):
    from myrmidon.core.lineage import stage_run

    return next(a.path for a in stage_run(ctx.workspace, stage)[0] if a.role == role)


def test_a_coupled_stage_compiles_on_the_coordinates_its_region_was_selected_on(ws_ctx):
    """After a classical run the region has to be selected again: naming the run's structure is
    no way round that, the render reads the new selection, and other atoms are not approved."""
    from tests.conftest import coupled_study, prepqm_answers

    from myrmidon.engines.inputs import system_file

    coupled_study(ws_ctx, [MD, _qmmm("first")])
    _ran(ws_ctx, "md")
    left = _left(ws_ctx, "md")
    for named in ({}, {"structure": left}):
        refused = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first", **named})
        assert refused.error.code == "QM_REGION_ON_OTHER_COORDINATES"
    from myrmidon.engines.mimic.partition_prepare import region_settings

    spec = read_protocol(ws_ctx.workspace)
    table = ws_ctx.workspace.root / "current_pp_info.dat"
    table.write_text(region_settings(ws_ctx, spec, spec.stages[1]).pp_table)
    selected = _select_on(ws_ctx, left, pp_info=ws_ctx.workspace.relpath(table))
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert prepared.ok, prepared.summary
    assert system_file(ws_ctx, read_protocol(ws_ctx.workspace), "cpmd_input") == next(
        a.path for a in selected.artifacts if a.role == "cpmd_input")
    run = REGISTRY.call("stage_run", ws_ctx, {"stage": "first", "preview": True})
    assert run.ok, run.summary
    _select_on(ws_ctx, left,
               selections=["add resname is ACT", "add resid is 2"])
    prepqm_answers(ws_ctx.process, "act_and_water_table")  # the stage's own call has a table
    other = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert other.error.code == "QM_SELECTION_NOT_APPROVED"


def test_a_stage_restarting_a_coupled_one_takes_its_coordinates_from_the_restart(ws_ctx):
    """c follows b, whose region was selected on a later frame: c reads b's restart, so what the
    latest selection read says nothing about it."""
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [_qmmm("a"), _qmmm("b"), _qmmm("c")])
    _ran(ws_ctx, "a")
    left = _left(ws_ctx, "a")
    _select_on(ws_ctx, left)
    _ran(ws_ctx, "b", {"structure": left})
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "c"})
    assert prepared.ok, prepared.summary


def test_a_classical_stage_after_a_coupled_one_compiles_on_what_that_left(ws_ctx):
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [_qmmm("hot"), MD])
    _ran(ws_ctx, "hot")
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"}).ok
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "stage_prepare"][-1]
    assert _left(ws_ctx, "hot") in {i.path for i in event.inputs}


@pytest.mark.parametrize("own", [MD, _qmmm("md")], ids=["classical", "coupled"])
def test_a_stage_that_starts_from_itself_runs_afresh_until_it_has_a_run(ws_ctx, own):
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [{**own, "starts_from": "md"}])
    _ran(ws_ctx, "md")
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "md", "extend_ps": 1.0,
                                                  "preview": True})
    assert goes_on.ok, goes_on.summary
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "stage_run"][-1]
    assert event.params["continue_run"] is True


def test_a_mandates_own_input_is_not_replaced_by_a_selection(ws_ctx):
    """A file the researcher named stands, whatever a selection wrote; a classical stage's
    compile takes the same index; and a fit reads no coupled input, so its region is on no
    coordinates of its own."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.engines.inputs import system_file

    coupled_study(ws_ctx, [MD, {"name": "fit", "kind": "force_matching", "qm_region": REGION}])
    _ran(ws_ctx, "md")
    fit = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "fit",
                                                  "overrides": {"stride": "[0,10,1]"}})
    assert fit.ok, fit.summary
    held = read_protocol(ws_ctx.workspace)
    mine = ws_ctx.workspace.stage("mine") / "mine.ndx"
    mine.write_text("[ System ]\n1\n")
    named = held.model_copy(deep=True)
    named.system.files = [f for f in named.system.files if f.kind != "index"] + [
        type(named.system.files[0])(path=ws_ctx.workspace.relpath(mine), kind="index")]
    assert system_file(ws_ctx, named, "index") == ws_ctx.workspace.relpath(mine)


def test_a_run_belongs_to_the_stage_it_was_submitted_for(ws_ctx):
    """Two stages may compile to the same bytes: a run of one is still no run of the other."""
    from tests.conftest import coupled_study

    from myrmidon.core.lineage import lineage, stage_files, stage_runs, stages_run

    gro = {"structure": "01_input/acetone_equilibrated.gro"}
    coupled_study(ws_ctx, [{**MD, "name": "one"}, {**MD, "name": "two", "starts_from": ""}])
    _ran(ws_ctx, "one", gro)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "two", **gro}).ok
    workspace = ws_ctx.workspace
    assert workspace.resolve(stage_files(workspace, "one")["tpr"]).read_text() == (
        workspace.resolve(stage_files(workspace, "two")["tpr"]).read_text())
    assert stage_runs(workspace, "one") and not stage_runs(workspace, "two")
    assert stages_run(workspace) == {"one"}
    written = next(a for a in stage_runs(workspace, "one")[0][0] if a.role == "trajectory")
    assert lineage(workspace).stages_behind(written.sha256) == {"one"}


def test_a_stage_starting_from_itself_tries_again_after_a_first_run_that_left_nothing(ws_ctx):
    from tests.conftest import coupled_study, wait_for

    coupled_study(ws_ctx, [{**MD, "starts_from": "md"}])
    ws_ctx.backend.outcomes = lambda spec: Failed(CRASHED)
    _, failed = prepare_and_run(ws_ctx, "md")
    assert not wait_for(ws_ctx, failed.job_id).ok
    ws_ctx.backend.outcomes = lambda spec: Completed()
    again = REGISTRY.call("stage_run", ws_ctx, {"stage": "md"})
    assert again.ok, again.summary


# how a coupled stage is told of the snapshot it starts from
SNAPSHOT_AS = [lambda path: {"snapshot": path}, lambda path: {"inputs": {"geometry": path}}]


@pytest.mark.parametrize("named", SNAPSHOT_AS, ids=["snapshot", "inputs"])
def test_a_coupled_snapshot_is_what_the_next_stage_reads(ws_ctx, named):
    """Recorded geometry passes lineage and is staged with GEOFILE; unrelated bytes refuse."""
    from tests.conftest import coupled_study

    from myrmidon.engines.mimic.cpmd_deck import has_keyword

    coupled_study(ws_ctx, [_qmmm("a"), _qmmm("b")])
    _ran(ws_ctx, "a")
    from myrmidon.core.lineage import stage_run as collected

    outputs = collected(ws_ctx.workspace, "a")[0]
    geometry = next(a for a in outputs if a.role == "geometry")
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "b"}).ok
    stranger = ws_ctx.workspace.stage("elsewhere") / "GEOMETRY"
    stranger.write_text(" 2 2 2 0 0 0\n")
    refused = REGISTRY.call("stage_run", ws_ctx, {
        "stage": "b", **named(ws_ctx.workspace.relpath(stranger))})
    assert not refused.ok
    submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "b",
                                                    **named(geometry.path)})
    assert submitted.ok, submitted.summary
    run_input = Path(submitted.command[1])
    restart = next(ln for ln in parse_cpmd(run_input.read_text())["CPMD"]
                   if ln.strip().upper().startswith("RESTART"))
    assert has_keyword(parse_cpmd(run_input.read_text()), "CPMD", "RESTART")
    assert "GEOFILE" in restart.upper() and (run_input.parent / "GEOMETRY").is_file()
    assert (run_input.parent / "GEOMETRY").read_bytes() == (
        ws_ctx.workspace.resolve(geometry.path).read_bytes())
    assert _harness_lines_unedited(ws_ctx, run_input)


def _harness_lines_unedited(ctx, run_input: Path) -> bool:
    """What the harness rewrote in a run's own copy of its input (the &MIMIC PATHS of the run's
    directory, a RESTART line's GEOFILE, a continuation's steps) is no edit by hand."""
    from myrmidon.engines.file_origin import edit_findings

    return edit_findings(ctx, ctx.workspace.relpath(run_input)) == []


def test_a_classical_snapshot_starts_a_stage_of_the_same_system(ws_ctx):
    """A frame of a simulated run reads as a run's does, and stands on the run it was cut
    from."""
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [MD, {**MD, "name": "next", "starts_from": "md"}])
    _ran(ws_ctx, "md")
    frames = REGISTRY.call("snapshot_select", ws_ctx, {"stage": "md", "n_frames": 1})
    assert frames.ok, frames.summary
    _ran(ws_ctx, "next", {"structure": frames.frames[0]["path"]})


def test_a_stride_past_the_dataset_refuses_before_it_books(fit_ready):
    REGISTRY.call("stage_prepare", fit_ready, {"stage": "fit",
                                               "overrides": {"stride": "[0,50,1]"}})
    refused = REGISTRY.call("stage_run", fit_ready, {"stage": "fit"})
    assert refused.error.code == "FM_STRIDE_BEYOND_DATASET"


@pytest.fixture
def frames(ws_ctx):
    """The complex under a mandate that minimises three frames of a reference and
    re-evaluates them; the reference's four frames, each moved on."""
    import MDAnalysis as mda

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [
        {"name": "frames", "kind": "energy_minimization", "steps": 10,
         "scan": {"parameter": "frames", "values": [0, 2, 3]}},
        {"name": "again", "kind": "single_point_calculation", "starts_from": "frames"}])
    ws = ws_ctx.workspace
    u = mda.Universe(str(ws.resolve(files["structure"])))
    with mda.Writer(str(ws.stage("input") / "ref.trr"), n_atoms=4) as w:
        for i in range(4):
            u.atoms.positions = u.atoms.positions + 0.1
            u.trajectory.ts.time = float(i)
            w.write(u.atoms)
    return files


def _ran_runs(ws_ctx, files, stage):
    reference = {"trajectory": "01_input/ref.trr"}
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage,
                                                   "structure": files["structure"]}).ok
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": stage, "inputs": reference,
                                              "walltime_min": 5})
    assert job.ok, job.summary
    return wait_for(ws_ctx, job.job_id)


def test_frames_minimised_in_one_job_are_each_accounted_for(ws_ctx, frames):
    done = _ran_runs(ws_ctx, frames, "frames")
    assert (done.ok, done.n_requested, done.n_minimised, done.n_converged) == (True, 3, 3, 3)


def test_minimised_frames_are_measured_against_the_reference(ws_ctx, frames):
    """The comparison a force field is judged by: the minimised frames' geometry against the
    frames they were minimised from."""
    done = _ran_runs(ws_ctx, frames, "frames")
    minimised = next(a.path for a in done.artifacts if a.role == "trajectory")
    geometry = REGISTRY.call("observable_measure", ws_ctx, {
        "structure": frames["structure"], "trajectory": minimised, "property": "pair_distance",
        "pairs": {"CA-CB": [1, 2]}, "reference": "01_input/ref.trr"})
    data = geometry.result.data
    assert (geometry.ok, data["n_frames"], data["mae"] is not None) == (True, 3, True)


def test_a_stage_that_never_ran_has_nothing_to_extend(ws_ctx, nvt_system):
    assert not REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0}).ok


def test_an_extension_without_continuing_is_refused(ws_ctx, nvt_ran_once):
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0})
    assert refused.error.code == "STAGE_EXTEND_WITHOUT_CONTINUE"


def test_a_stage_after_a_classical_run_starts_with_a_fresh_wavefunction(ws_ctx):
    """A coupled stage continues a run's restart, unless the run it starts from left none."""
    from myrmidon.core.lineage import stage_run as collected
    from myrmidon.engines.mimic.cpmd_deck import keyword_value
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd

    coupled_study(ws_ctx, [
        {"name": "em", "kind": "energy_minimization", "steps": 100},
        {"name": "first", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
         "steps": 10, "qm_region": REGION}])
    restart = "&CPMD/RESTART COORDINATES VELOCITIES WAVEFUNCTION"
    ws = ws_ctx.workspace
    assert collected(ws, "em") is None
    before = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert before.ok, before.summary
    sections = parse_cpmd(ws.resolve(before.files["cpmd_input"]).read_text())
    assert keyword_value(sections, restart) == "True"  # what the run before leaves is not known
    em = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "em"})
    assert em.ok, em.summary
    run = REGISTRY.call("stage_run", ws_ctx, {"stage": "em", "walltime_min": 5})
    assert run.ok, run.summary
    assert REGISTRY.call("job_status", ws_ctx, {"job_id": run.job_id,
                                                "wait_seconds": 15}).ok
    left = next(a.path for a in collected(ws, "em")[0] if a.role == "structure")
    selected = REGISTRY.call("qm_region", ws_ctx, {
        "topology": "01_input/acetone_equilibrated.top", "coords": left,
        "selections": ["add resname is ACT"], "padding_nm": 0.4})
    assert selected.ok, selected.summary
    after = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert after.ok, after.summary
    sections = parse_cpmd(ws.resolve(after.files["cpmd_input"]).read_text())
    assert keyword_value(sections, restart) is None


def test_stage_preview_exposes_unread_layout_facts(ws_ctx, nvt_system, monkeypatch):
    from dataclasses import replace

    from myrmidon.core.observation import model_view
    from myrmidon.execution import jobs as stage_jobs

    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"})
    assert prepared.ok
    engine = stage_jobs._engine_of(read_protocol(ws_ctx.workspace).stage("nvt"))
    from myrmidon.engines.reading import Reading

    unread_engine = replace(engine, layout_facts=lambda *args: Reading({"atoms": "invalid"}))
    monkeypatch.setattr(stage_jobs, "_engine_of", lambda stage: unread_engine)
    result = model_view(REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True}))
    assert [f["details"]["section"] for f in result["findings"]
            if f["id"] == "READER_DATA_UNREAD"] == ["atoms"]


def test_stage_preview_exposes_unread_frame_history(ws_ctx, nvt_system, monkeypatch):
    from dataclasses import replace

    from myrmidon.core.observation import model_view
    from myrmidon.engines.reading import Unread
    from myrmidon.execution import jobs as stage_jobs

    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"})
    assert prepared.ok
    engine = stage_jobs._engine_of(read_protocol(ws_ctx.workspace).stage("nvt"))
    finding = Unread("completed frames", 1, "{", "invalid JSON").finding("frames.json")
    unread_engine = replace(engine, scan_frames=lambda *args: (None, [finding]))
    monkeypatch.setattr(stage_jobs, "_engine_of", lambda stage: unread_engine)
    result = model_view(REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True}))
    assert any(f.get("details") == finding.details for f in result["findings"])


@pytest.mark.parametrize("supplied", [{}, {"trajectory": "absent.xtc"}])
def test_stage_preview_exposes_input_selection_findings(ws_ctx, nvt_system, monkeypatch, supplied):
    from dataclasses import replace

    from myrmidon.core.observation import model_view
    from myrmidon.engines.reading import Unread
    from myrmidon.execution import jobs as stage_jobs

    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"}).ok
    engine = stage_jobs._engine_of(read_protocol(ws_ctx.workspace).stage("nvt"))
    finding = Unread("trajectory frames", 1, "structure + trajectory", "unread").finding("bad.xtc")
    unread_engine = replace(engine, stage_inputs=lambda *args: (supplied, [finding]))
    monkeypatch.setattr(stage_jobs, "_engine_of", lambda stage: unread_engine)
    result = model_view(REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True}))
    assert any(f.get("details") == finding.details for f in result["findings"])


def test_stage_submission_preserves_job_construction_findings(ws_ctx, nvt_system, monkeypatch):
    from dataclasses import replace

    from myrmidon.core.observation import model_view
    from myrmidon.engines.reading import Unread
    from myrmidon.execution import jobs as stage_jobs

    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"}).ok
    engine = stage_jobs._engine_of(read_protocol(ws_ctx.workspace).stage("nvt"))
    finding = Unread("cached run input", 1, "{", "invalid JSON").finding("run.json")

    def build(*args):
        return replace(engine.build_job(*args), findings=[finding])

    monkeypatch.setattr(stage_jobs, "_engine_of", lambda stage: replace(engine, build_job=build))
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"})
    assert obs.ok, obs.summary
    assert any(f.get("details") == finding.details for f in model_view(obs)["findings"])


def test_an_automatically_partitioned_stage_can_run_under_its_approved_system(ws_ctx):
    from tests.conftest import prepqm_answers

    call, mandates = _study_before_selecting(ws_ctx, [
        _qmmm("first", qm_region={"components": ["solute"]})])
    write_study(ws_ctx, call)
    held = mandates.read_mandate(ws_ctx.workspace)
    mandates.record_approval(ws_ctx.workspace, held, approver="researcher", via="terminal")
    prepqm_answers(ws_ctx.process, "ids_table")
    REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "first"})
    assert submitted.ok, submitted.model_dump()


# --- a run through several stages --------------------------------------------------------

#: a second classical stage that continues the first, and a deliverable over each
THEN = {"name": "longer", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
        "steps": 500, "starts_from": "nvt"}

MEASURED = [{"name": "T nvt", "property": "temperature", "over": "nvt"},
            {"name": "T longer", "property": "temperature", "over": "longer"}]


@pytest.fixture
def two_stages(ws_ctx):
    """The protein and ligand under an approved mandate of two NVT stages, a temperature
    to measure over each; nothing prepared."""
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE, THEN],
                   deliverables=MEASURED)
    return ws_ctx


def _calls(ctx, *tools) -> list[tuple[str, str]]:
    """(tool, the stage or deliverable it names) of each recorded call of these tools."""
    return [(ev.tool, ev.params.get("stage") or ev.params.get("deliverable", ""))
            for ev in ctx.workspace.ledger.events() if ev.tool in tools and ev.kind == "call"]


def test_a_run_through_a_stage_prepares_runs_collects_and_measures_each_in_order(two_stages):
    walked = REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "longer"})
    assert (walked.ok, _calls(two_stages, "stage_prepare", "stage_run",
                              "observable_measure")) == (True, [
        ("stage_prepare", "nvt"), ("stage_run", "nvt"), ("observable_measure", "T nvt"),
        ("stage_prepare", "longer"), ("stage_run", "longer"),
        ("observable_measure", "T longer")])


def test_a_run_through_a_stage_returns_at_the_first_stopping_finding(two_stages):
    """The first stage's job fails: the walk returns with it and starts no later stage."""
    two_stages.backend.outcomes = lambda spec: Failed(
        GROMACS_FIXTURES / "mdrun_settle_crash.log")
    walked = REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "longer"})
    assert (walked.ok, walked.stopped_at, _calls(two_stages, "stage_run")) == (
        False, "nvt", [("stage_run", "nvt")])


def test_a_wait_past_the_call_limit_returns_the_job_to_poll(two_stages, monkeypatch):
    """A job still queued when the call's wait ends."""
    from myrmidon.core.observation import JobState
    from myrmidon.execution.backend import JobStatus

    monkeypatch.setattr(two_stages.backend, "poll",
                        lambda handle, spec: JobStatus(state=JobState.RUNNING))
    walked = REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "longer",
                                                     "wait_seconds": 1})
    assert (walked.ok, walked.running, bool(walked.job_id)) == (True, "nvt", True)


def test_a_walk_called_again_attaches_to_the_running_job_and_submits_nothing_twice(
        two_stages, monkeypatch):
    from myrmidon.core.observation import JobState
    from myrmidon.execution.backend import JobStatus

    with monkeypatch.context() as held:
        held.setattr(two_stages.backend, "poll",
                     lambda handle, spec: JobStatus(state=JobState.RUNNING))
        REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "longer",
                                                "wait_seconds": 1})
    again = REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "longer"})
    assert (again.ok, _calls(two_stages, "stage_run")) == (
        True, [("stage_run", "nvt"), ("stage_run", "longer")])


def test_a_walk_is_not_a_preview_of_one_stage():
    with pytest.raises(ValueError):
        StageRunParams(stage="nvt", through="longer", preview=True)


def test_a_walk_through_a_stage_before_its_first_is_refused(two_stages):
    refused = REGISTRY.call("stage_run", two_stages, {"stage": "longer", "through": "nvt"})
    assert refused.error.code == "STAGE_WALK_ORDER"


def test_a_stage_prepared_by_hand_is_not_prepared_again_by_the_walk(two_stages):
    REGISTRY.call("stage_prepare", two_stages, {"stage": "nvt"})
    REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "nvt"})
    assert _calls(two_stages, "stage_prepare") == [("stage_prepare", "nvt")]


def _held_running(monkeypatch, ctx):
    from myrmidon.core.observation import JobState
    from myrmidon.execution.backend import JobStatus

    monkeypatch.setattr(ctx.backend, "poll",
                        lambda handle, spec: JobStatus(state=JobState.RUNNING))


def test_a_stage_prepared_anew_while_its_job_is_in_flight_is_not_submitted_beside_it(
        two_stages, monkeypatch):
    _held_running(monkeypatch, two_stages)
    REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "wait_seconds": 1})
    REGISTRY.call("stage_prepare", two_stages, {"stage": "nvt"})
    again = REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "longer",
                                                    "wait_seconds": 1})
    assert (again.error.code, _calls(two_stages, "stage_run")) == (
        "STAGE_JOB_IN_FLIGHT", [("stage_run", "nvt")])


def test_a_stage_whose_run_failed_stops_a_walk_made_again(two_stages):
    two_stages.backend.outcomes = lambda spec: Failed(
        GROMACS_FIXTURES / "mdrun_settle_crash.log")
    REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "longer"})
    again = REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "longer"})
    assert (again.error.code, _calls(two_stages, "stage_run")) == (
        "STAGE_RUN_FAILED", [("stage_run", "nvt")])


def test_a_run_collected_outside_the_walk_is_diagnosed_by_it(two_stages, monkeypatch):
    with monkeypatch.context() as held:
        _held_running(held, two_stages)
        job = REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "wait_seconds": 1}).job_id
    wait_for(two_stages, job)
    REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "nvt"})
    assert _calls(two_stages, "stage_inspect") == [("stage_inspect", "nvt")]


def test_a_deliverable_already_measured_is_not_measured_again_by_the_walk(two_stages):
    REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "nvt"})
    REGISTRY.call("stage_run", two_stages, {"stage": "nvt", "through": "nvt"})
    assert _calls(two_stages, "observable_measure") == [("observable_measure", "T nvt")]


# (a step's result, whether it is a judgment point): a failure; a finding that stops a
# call; one that is the researcher's; a fact
STEPS = [({"ok": False, "summary": "s"}, True),
         ({"ok": True, "summary": "s", "findings": [{"id": "X", "message": "m",
                                                      "severity": "block"}]}, True),
         ({"ok": True, "summary": "s", "findings": [{"id": "X", "message": "m",
                                                      "severity": "warn"}]}, True),
         ({"ok": True, "summary": "s", "findings": [{"id": "X", "message": "m",
                                                      "severity": "info"}]}, False)]


@pytest.mark.parametrize("result,stops", STEPS)
def test_a_walk_stops_at_a_step_that_needs_judgment(result, stops):
    from myrmidon.core.observation import Observation
    from myrmidon.orchestration.walk import _stopping

    assert _stopping(Observation.model_validate(result)) is stops


def test_a_walk_takes_no_sizing_of_one_stages_run():
    with pytest.raises(ValueError):
        StageRunParams(stage="nvt", through="longer", cores=4)


def test_a_coupled_stage_runs_at_the_step_settled_on_it_by_name(ws_ctx):
    """The stage's other engine's input does not hold the key, and is not held to it."""
    coupled_study(ws_ctx, [{"name": "md", "kind": "molecular_dynamics", "regime": "qmmm",
                            "qm_region": REGION, "ensemble": "NVT", "temperature_k": 300,
                            "steps": 100}],
                  decisions_yours=[{"said": "4 au", "target": "md",
                                    "keys": {"&CPMD/TIMESTEP": 4}}])
    _, submitted = prepare_and_run(ws_ctx, "md")
    assert submitted.ok


def test_a_prepared_stage_that_compiles_no_run_input_is_not_prepared_again(fitting):
    """A fit stage prepared with its stride: the walk keeps that preparation."""
    REGISTRY.call("stage_prepare", fitting, {"stage": "fit",
                                             "overrides": {"stride": "[0,10,1]"}})
    REGISTRY.call("stage_run", fitting, {"stage": "fit", "wait_seconds": 1})
    assert _calls(fitting, "stage_prepare") == [("stage_prepare", "fit")]


def test_a_stage_prepared_again_over_its_own_files_is_its_preparation(fitting):
    """A preparation that failed for want of a parameter, then made with it: the walk keeps
    the second and prepares no third."""
    REGISTRY.call("stage_prepare", fitting, {"stage": "fit"})
    REGISTRY.call("stage_prepare", fitting, {"stage": "fit",
                                             "overrides": {"stride": "[0,10,1]"}})
    REGISTRY.call("stage_run", fitting, {"stage": "fit", "wait_seconds": 1})
    assert len(_calls(fitting, "stage_prepare")) == 2


#: a minimisation, and the dynamics that starts from what it leaves
MINIMISED_FIRST = [{"name": "em", "kind": "energy_minimization", "steps": 200},
                   {**THEN, "name": "nvt", "starts_from": "em"}]
WALK = ("stage_run", {"stage": "em", "through": "nvt"})
JOB = "the job the call before submitted"
# (the calls made, the last one's code, the stages submitted): the walk stops after a
# minimisation that stopped short of its tolerance, whether it collected the run or a
# job_status did; the next stage, called by itself, runs
UNCONVERGED = [
    ([WALK], "STAGE_COLLECTED_WITH_A_FINDING", ["em"]),
    ([WALK, ("stage_run", {"stage": "nvt", "through": "nvt"})], None, ["em", "nvt"]),
    ([("stage_prepare", {"stage": "em"}), ("stage_run", {"stage": "em"}),
      ("job_status", {"job_id": JOB, "wait_seconds": 10}), WALK],
     "STAGE_COLLECTED_WITH_A_FINDING", ["em"]),
]


@pytest.mark.parametrize("calls, code, submitted", UNCONVERGED)
def test_a_walk_stops_after_a_minimisation_that_did_not_converge(ws_ctx, calls, code,
                                                                 submitted):
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], MINIMISED_FIRST)
    unconverged = Completed(log=GROMACS_FIXTURES / "mdrun_em_not_converged.log")
    ws_ctx.backend.outcomes = lambda spec: unconverged if "em" in spec.argv else Completed()
    made = None
    for tool, params in calls:
        made = REGISTRY.call(tool, ws_ctx, {k: made.job_id if v == JOB else v
                                            for k, v in params.items()})
    assert (made.error.code if made.error else None,
            [stage for _, stage in _calls(ws_ctx, "stage_run")]) == (code, submitted)


@pytest.mark.parametrize("options,code", [
    ({}, "STAGE_WALLTIME_REQUIRED"),
    ({"walltime_min": 1, "cores": 1}, "STAGE_LAYOUT_CAPACITY"),
    ({"walltime_min": 1, "continue_run": True}, "SEED_TRANSFORMATION_UNAVAILABLE"),
    ({"walltime_min": 1, "extend_ps": 1}, "SEED_TRANSFORMATION_UNAVAILABLE"),
    ({"walltime_min": 1, "snapshot": "anything"}, "SEED_TRANSFORMATION_UNAVAILABLE"),
    ({"walltime_min": 1, "inputs": {"tpr": "other"}}, "SEED_INPUT_IDENTITY"),
])
def test_a_compiled_seeds_run_resource_and_transform_contract(supplied_study, options, code):
    from myrmidon.execution.jobs import run_findings
    from myrmidon.tools.stage import StageRunParams

    (supplied_study.workspace.root / "other").write_bytes(b"other")
    params = StageRunParams(stage="supplied", **options).sized(supplied_study)
    assert code in {f.id for f in run_findings(supplied_study, params)}


# (the overrides the compiled seed was prepared with last; the CUTOFF the submitted input
# states): a copy with the caller's keys recorded as splices of the approved bytes is the
# approved seed at the gate, and it is what the job reads, its companion beside it
@pytest.mark.parametrize("overrides, cutoff", [({}, "70"), ({"&SYSTEM/CUTOFF": "90."}, "90.")],
                         ids=["as_supplied", "spliced"])
def test_a_spliced_compiled_seed_is_submitted_as_approved(supplied_study, overrides, cutoff):
    from myrmidon.engines.mimic.cpmd_deck import keyword_value

    REGISTRY.call("stage_prepare", supplied_study, {"stage": "supplied", "overrides": overrides})
    run = REGISTRY.call("stage_run", supplied_study,
                        {"stage": "supplied", "walltime_min": 5, "cores": 2})
    ws = supplied_study.workspace
    read = next(ws.resolve(i.path) for i in _calls_events(supplied_study)[-1].inputs
                if i.role == "inputs.cpmd_input")
    companion = next((a for a in run.artifacts if a.role == "companion:extra/data"), None)
    assert (run.ok, keyword_value(parse_cpmd(read.read_text()), "&SYSTEM/CUTOFF"),
            ws.resolve(companion.path).read_bytes() if companion else None) == (
        True, cutoff, b"declared companion bytes\n"), run.summary


def test_a_splice_record_no_preparation_wrote_is_refused_at_the_gate(supplied_study):
    """The wiring: a forged copy and record named as the run's input stop the submission
    (core/supplied.py::supplied_identity holds the rule)."""
    from tests.unit.core.test_supplied import _forged

    ws = supplied_study.workspace
    REGISTRY.call("stage_prepare", supplied_study, {"stage": "supplied",
                                                    "overrides": {"&SYSTEM/CUTOFF": "90."}})
    prepared = ws.resolve(stage_files(ws, "supplied")["cpmd_input"])
    pin = read_protocol(ws).stage("supplied").seed.deck("cpmd_input").pin
    forged = _forged(ws, prepared, pin, "beside")
    run = REGISTRY.call("stage_run", supplied_study, {
        "stage": "supplied", "walltime_min": 5, "cores": 2,
        "inputs": {"cpmd_input": ws.relpath(forged)}})
    assert run.error.code == "SEED_INPUT_IDENTITY", run.summary


def _calls_events(ctx):
    return [e for e in ctx.workspace.ledger.events() if e.tool == "stage_run" and e.ok]


def test_job_status_delivers_failed_refresh_evidence(ws_ctx, monkeypatch):
    from myrmidon.core.observation import JobState, model_view
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import open_jobstore

    observed = "2026-01-01T00:00:00+00:00"
    store = open_jobstore(ws_ctx.workspace)
    job = store.add(ws_ctx.backend.name, "42",
                    JobSpec(argv=["engine"], cwd=ws_ctx.workspace.root), meta={
                        "kind": "mimic", "observed_at": observed,
                        "backend_detail": "last backend response", "exit_signal": 9})
    store.update(job, JobState.RUNNING)
    polls = []

    def unavailable(handle, spec):
        polls.append(handle)
        raise OSError("scheduler unavailable")

    monkeypatch.setattr(ws_ctx.backend, "poll", unavailable)
    events = len(list(ws_ctx.workspace.ledger.events()))
    obs = REGISTRY.call("job_status", ws_ctx, {"job_id": job, "wait_seconds": 1})
    fresh = model_view(obs)["freshness"]["jobs"][0]
    assert polls == ["42"]
    assert (obs.ok, obs.state, obs.record) == (True, "RUNNING", False)
    assert (fresh["job_id"], fresh["observed_at"], fresh["refresh_status"],
            fresh["refresh_error"], fresh["backend_detail"], fresh["exit_signal"]) == (
        job, observed, "failed", "OSError: scheduler unavailable", "last backend response", 9)
    assert fresh["last_refresh_attempt_at"] > observed
    assert len(list(ws_ctx.workspace.ledger.events())) == events
