"""stage_prepare, one call, on a planted system: what a stage compiles from the mandate.
grompp answers with the -pp it wrote for the same stage (tests/fixtures/gromacs/README.md)."""

import json

import pytest
from tests.conftest import (
    REGION,
    RENDERS,
    RESTRAINED,
    _approved,
    _prepared,
    _qmmm,
    _restrained,
    _select_on,
    _study_before_selecting,
    coupled_study,
)

from myrmidon.core import mandate as mandates
from myrmidon.core.mandate import read_mandate
from myrmidon.core.tool import REGISTRY
from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.mimic.cpmd_values import value_line


@pytest.mark.parametrize("stage,call,switches,holds,breaks", RENDERS)
def test_a_stage_compiles_its_values_from_the_mandate(ws_ctx, complex_system, stage, call,
                                                      switches, holds, breaks):
    _approved(ws_ctx, complex_system)
    prepared = _prepared(ws_ctx, complex_system, switches, stage=stage, **call)
    assert {key: prepared.values["mdp"].get(key) for key in holds} == holds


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
    {"name": "anneal", "kind": "minimize", "regime": "qmmm", "steps": 300,
     "temperature_k": 300, "qm_region": REGION},
    {"name": "nve_check", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE",
     "steps": 1000, "starts_from": "anneal", "qm_region": REGION},
    {"name": "heat", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT", "steps": 1500,
     "starts_from": "anneal", "temperature_k": {"to_k": 300, "start_k": 3.4},
     "qm_region": REGION},
    {"name": "production", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT",
     "steps": 5000, "temperature_k": 300, "qm_region": REGION}]


@pytest.mark.parametrize("stage", [s["name"] for s in COUPLED])
def test_a_coupled_stage_is_prepared_in_one_call_from_the_mandate_alone(ws_ctx, stage):
    """A complete run input and its compiled MM half; the charge and spin are the stage's."""
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.cpmd_values import keyword_value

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
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.cpmd_values import keyword_value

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
    held = coupled_study(ws_ctx, COUPLED)
    assert {f.kind for f in held.system.files} >= {"cpmd_input", "index", "qm_selection"}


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

    coupled_study(ws_ctx, [{"name": "reference", "kind": "single_point", "regime": "qmmm",
                            "qm_region": REGION}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "reference"})
    assert prepared.ok, prepared.summary
    ws = ws_ctx.workspace
    run_input = ArtifactRef.from_path(ws.resolve(prepared.files["cpmd_input"]), "cpmd_input",
                                      root=ws.root)
    assert lineage(ws).rendered_from(run_input.path, run_input.sha256).startswith(
        "cpmd.single_point@v")


def _spin_study(ws_ctx, charge, multiplicity, locks):
    """A coupled stage of acetone stating this charge and spin, under the researcher's locks."""
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [{"name": "run", "kind": "dynamics", "regime": "qmmm",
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



def _method_table(ctx, held):
    from myrmidon.engines.mimic.partition_prepare import region_settings

    table = ctx.workspace.root / "current_pp_info.dat"
    table.write_text(region_settings(ctx, held, held.method.stages[0]).pp_table)
    return ctx.workspace.relpath(table)


def test_a_stage_reads_the_region_selected_for_it(ws_ctx):
    """Two selections a mandate holds, each read by the stage it was made for."""
    from myrmidon.analysis.tools_dataset import DatasetCollectParams
    from myrmidon.engines.inputs import system_file

    call, mandates = _study_before_selecting(ws_ctx, [_qmmm("one"), _qmmm("two", starts_from="")])
    planned = mandates.Mandate(question="q", system={"hamiltonian": call["hamiltonian"]},
                               method={"stages": call["stages"]})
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
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok, written.summary
    held = read_mandate(ws_ctx.workspace)
    mandates.record_approval(ws_ctx.workspace, held, approver="researcher", via="terminal")
    for name in picks:
        prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": name})
        assert prepared.ok, prepared.summary
        assert system_file(ws_ctx, held, "cpmd_input", name) == picks[name]["cpmd_input"]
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
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok and written.status == "ready", written.summary
    held = mandates.read_mandate(ws_ctx.workspace)
    assert held.method.stage("first").qm_region.charge == 0
    assert {"first.qm_region.charge", "second.qm_region.charge"} <= {
        lock for p in held.decisions.proposed for lock in p.locks}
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
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok, written.summary
    mandates.record_approval(ws_ctx.workspace, mandates.read_mandate(ws_ctx.workspace),
                             approver="researcher", via="terminal")
    selected = _select_on(ws_ctx, "01_input/acetone_equilibrated.gro",
                          pp_info=_method_table(ws_ctx, read_mandate(ws_ctx.workspace)))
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

    held = coupled_study(ws_ctx, [{"name": "production", "kind": "dynamics",
                                   "regime": "qmmm", "ensemble": "NVE", "steps": 10,
                                   "qm_region": REGION}])
    ws = ws_ctx.workspace
    _select_on(ws_ctx, "01_input/acetone_equilibrated.gro", pp_info=_method_table(ws_ctx, held))
    own = ws.stage("input") / "own.ndx"
    own.write_text("[ Custom ]\n1 2\n")
    region = ws.resolve(latest_outputs(ws, "qm_region")["index"])
    held.system.files = [f for f in held.system.files if f.kind != "index"]
    held.system.files.append(mandates.SystemFile(path=ws.relpath(own), kind="index"))
    mandates.write_mandate(ws, held)
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production"})
    assert prepared.ok, prepared.summary
    event = [ev for ev in ws.ledger.events() if ev.tool == "stage_prepare"][-1]
    made = next(a for a in event.outputs if a.role == "index")
    assert (made.sha256, {(a.path, a.sha256) for a in event.inputs if a.role == "index"}) == (
        sha256_file(ws.resolve(made.path)),
        {(ws.relpath(p), sha256_file(p)) for p in (own, region)})


def test_preparation_refuses_a_skewed_starting_structure(ws_ctx):
    coupled_study(ws_ctx, [{"name": "production", "kind": "dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 10, "qm_region": REGION}])
    ws = ws_ctx.workspace
    held = read_mandate(ws)
    source = ws.resolve(next(f.path for f in held.system.files if f.kind == "structure"))
    structure = source.with_name("skewed.gro")
    structure.write_text("\n".join([*source.read_text().splitlines()[:-1],
                                    "3 3 3 0 0 0 0 1 1"]) + "\n")
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production",
                                                "structure": ws.relpath(structure)})
    assert obs.error.code == "QMMM_BOX_NOT_RECTANGULAR"


def test_stage_preparation_records_the_mandate_identity_it_compiled(ws_ctx, complex_system):
    _approved(ws_ctx, complex_system)
    prepared = _prepared(ws_ctx, complex_system, 'none', stage='production')
    event = ws_ctx.workspace.ledger.get(prepared.provenance_id)
    assert event.result is not None
    assert event.result.stage == 'production'
    assert event.result.mandate_digest == mandates.compute_digest(
        ws_ctx.workspace, read_mandate(ws_ctx.workspace))


def test_a_coupled_stage_is_partitioned_by_the_tool_its_adapter_names(ws_ctx, monkeypatch):
    from types import SimpleNamespace

    from myrmidon.core.mandate import Mandate, Stage
    from myrmidon.core.observation import Observation
    from myrmidon.engines.qm import PreparedPartition
    from myrmidon.execution import tools_stage as preparation

    stage = Stage(name="run", kind="dynamics", ensemble="NVE", steps=1)
    mandate = Mandate(question="q")
    expected = Observation(ok=True, summary="partitioned")
    requests, calls = [], []

    def prepare(ctx, request):
        requests.append((ctx, request.mandate, request.stage, request.structure, request.topology))
        return PreparedPartition({"stage": request.stage.name, "coords": request.structure})

    owner = SimpleNamespace(tool="other_partition", prepare_partition=prepare)
    monkeypatch.setattr(preparation, "qm_partitioner", lambda: owner)
    def call(name, ctx, params):
        calls.append((name, ctx, params))
        return expected
    monkeypatch.setattr(REGISTRY, "call", call)
    assert preparation._partition(ws_ctx, mandate, stage, "coords", "top") == (expected, [])
    assert requests == [(ws_ctx, mandate, stage, "coords", "top")]
    assert calls == [("other_partition", ws_ctx, {"stage": "run", "coords": "coords"})]


def test_a_stage_with_no_partitioning_engine_is_prepared_without_one(
        ws_ctx, complex_system, monkeypatch):
    from myrmidon.execution import tools_stage as preparation

    _approved(ws_ctx, complex_system)
    monkeypatch.setattr(preparation, "qm_partitioner", lambda: None)
    prepared = _prepared(ws_ctx, complex_system, "none", stage="production")
    assert prepared.ok
    assert not [event for event in ws_ctx.workspace.ledger.events() if event.tool == "qm_region"]


def test_stage_preparation_records_generated_partition_inputs(ws_ctx):
    from tests.conftest import prepqm_answers

    call, _ = _study_before_selecting(ws_ctx, [
        _qmmm("first", qm_region={"components": ["solute"]})])
    REGISTRY.call("mandate_write", ws_ctx, call)
    prepqm_answers(ws_ctx.process, "ids_table")
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    partition = next(e for e in ws_ctx.workspace.ledger.events() if e.tool == "qm_region")
    table = next(i for i in partition.inputs if i.path.endswith("pp_info.dat"))
    event = ws_ctx.workspace.ledger.get(prepared.provenance_id)
    assert table.sha256 in {a.sha256 for a in event.outputs}


def test_unpartitioned_stage_waits_for_its_predecessors_coordinates(ws_ctx):
    call, _ = _study_before_selecting(ws_ctx, [
        {"name": "relax", "kind": "minimize", "steps": 100},
        _qmmm("coupled", qm_region={"components": ["solute"]})])
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "coupled"})
    assert not prepared.ok
    assert prepared.error.code == "STAGE_RUN_INPUT_LATER"


def test_fragmented_instantiated_moleculetype_blocks_stage_prepare(ws_ctx, complex_system,
                                                                     monkeypatch):
    from myrmidon.analysis import selection
    from myrmidon.core.validation import Precondition

    _approved(ws_ctx, complex_system)
    held = selection.mandate_manifest

    def fragmented(ctx, mandate):
        made = held(ctx, mandate)
        apart = Precondition(id="TOPOLOGY_MOLECULE_FRAGMENTED", message="LIG: 2 pieces")
        return made.model_copy(update={"findings": [*made.findings, apart]})

    monkeypatch.setattr(selection, "mandate_manifest", fragmented)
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
    REGISTRY.call("mandate_write", ws_ctx, call)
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
    written = REGISTRY.call("mandate_write", ws_ctx, {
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


PULLED = {"pull": "yes", "pull-ngroups": 2, "pull-ncoords": 2, "pull-group1-name": "Protein",
          "pull-group2-name": "LIG", "pull-coord1-type": "umbrella",
          "pull-coord2-type": "umbrella", "pull-coord1-groups": "1 2",
          "pull-coord2-groups": "1 2", "pull-coord2-k": 1000, "awh2-dim1-force-constant": 500}


def test_indexed_engine_keys_render_as_known_keys(ws_ctx, complex_system):
    _approved(ws_ctx, complex_system)
    prepared = _prepared(ws_ctx, complex_system, "none", stage="production",
                         overrides=PULLED)
    written = {key: prepared.values["mdp"].get(key) for key in PULLED}
    assert (written, [f.id for f in prepared.findings if f.id == "MDP_KEY_UNKNOWN"]) == (
        PULLED, [])


#: what a caller sets on a coupled stage beyond its template: a dispersion block, an &ATOMS
#: constraint, local thermostats, and spin polarisation on a singlet (broken symmetry)
BEYOND_TEMPLATE = {
    "&VDW/EMPIRICAL CORRECTION": "VDW PARAMETERS\nALL DFT-D2",
    "&ATOMS/CONSTRAINTS": "FIX ATOMS\n1\n1",
    "&CPMD/NOSE IONS LOCAL": "1\n300. 3000. 1 10",
    "&CPMD/LSD": True,
}


def test_a_coupled_stage_writes_every_block_its_caller_sets(ws_ctx):
    from myrmidon.engines.mimic.cpmd_deck import atoms_species
    from myrmidon.engines.mimic.cpmd_values import keyword_value

    coupled_study(ws_ctx, [{"name": "run", "kind": "dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 50, "qm_region": {
                                "components": ["solute"], "charge": 0, "multiplicity": 1}}])
    system = parse_cpmd(ws_ctx.workspace.resolve(next(
        f.path for f in read_mandate(ws_ctx.workspace).system.files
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
    from myrmidon.engines.mimic.cpmd_deck import atoms_species, section_blocks
    from myrmidon.engines.mimic.cpmd_values import keyword_value

    ws = ws_ctx.workspace
    (ws.root / "optimise.inp").write_text(OPTIMISATION)
    (ws.root / "plumed.dat").write_text("DISTANCE ATOMS=1,2 LABEL=d\n")
    held = coupled_study(ws_ctx, [{
        "name": "opt", "kind": "task", "regime": "qmmm",
        "qm_region": {"components": ["solute"], "charge": 0, "multiplicity": 1},
        "seed": {"files": [
            {"source": "optimise.inp", "destination": "optimise.inp", "role": "cpmd_input"},
            {"source": "plumed.dat", "destination": "plumed.dat", "role": "companion"}]}}])
    system = parse_cpmd(ws.resolve(next(f.path for f in held.system.files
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
