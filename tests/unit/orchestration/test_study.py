"""session_summary / `myrmidon summary`: the harness made visible."""

import json

import pytest
from tests.conftest import script_writer

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.orchestration.study import render, statusline


def _script(ws, name, body):
    path = ws.root / "analysis" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return ws.relpath(path)


def test_session_summary_counts_everything_that_went_through(ws_ctx):
    ws = ws_ctx.workspace
    REGISTRY.call("file_write", ws_ctx, {"path": "notes/a.txt", "content": "hi"})
    ok = _script(ws, "ok.py", "open('r.txt','w').write('1')\n")
    ws_ctx.backend = SimulatedBackend(writers=[script_writer(["r.txt"])])
    run = REGISTRY.call(
        "script_run", ws_ctx,
        {"script": ok, "kind": "glue", "outputs": ["r.txt"], "wait_seconds": 20,
         "walltime_min": 30},
    )
    assert run.ok, run.summary
    refused = REGISTRY.call("script_run", ws_ctx,
                            {"script": "missing.py", "kind": "glue", "outputs": ["x"]})
    assert not refused.ok
    n_before = sum(1 for _ in ws.ledger.events())

    obs = REGISTRY.call("session_summary", ws_ctx, {"since": "session"})
    assert obs.ok
    assert sum(1 for _ in ws.ledger.events()) == n_before  # reading is not an event
    tools = {t.tool: t for t in obs.tools}
    assert tools["file_write"].calls == 1
    assert tools["script_run"].calls == 2 and tools["script_run"].failed == 0
    assert obs.gate_refusals == 1
    assert len(obs.jobs) == 1 and obs.jobs[0].state == "COMPLETED"
    assert obs.core_h_submitted == 0.5
    assert obs.core_h_consumed is not None and obs.core_h_consumed >= 0
    assert obs.n_artifacts == 2  # notes/a.txt + r.txt
    assert obs.artifacts_by_role == {"file": 1, "output": 1}
    assert obs.scripts and obs.scripts[0].endswith("ok.py")

    text = render(obs)
    assert "script_run" in text and "core-h" in text
    line = statusline(ws)
    assert line.startswith("myrmidon test-study") and "last: script_run" in line


def test_status_write_failure_preserves_success_and_record(ws_ctx, monkeypatch):
    from myrmidon.orchestration import study

    def fail(*args, **kwargs):
        raise OSError('status filesystem unavailable')
    monkeypatch.setattr(study, 'write_status', fail)
    obs = REGISTRY.call('file_write', ws_ctx, {'path': 'notes.txt', 'content': 'notes'})
    assert obs.ok and obs.study
    assert (ws_ctx.workspace.root / 'notes.txt').read_text() == 'notes'
    assert any(ev.event_id == obs.provenance_id and ev.ok
               for ev in ws_ctx.workspace.ledger.events())
    warning = next(f for f in obs.findings if f.id == 'STATUS_UPDATE_FAILED')
    assert 'status filesystem unavailable' in warning.message


# (the job's state when the tick polls it, whether it is still running): a running job and one
# the tick collects each update the study's views, a failure to write them said
@pytest.mark.parametrize('polled,running', [('RUNNING', True), ('COMPLETED', False)])
def test_a_tick_updates_the_studys_views_for_every_job_it_polls(ws_ctx, monkeypatch, polled,
                                                                running):
    from myrmidon.execution.backend import JobSpec, JobState, JobStatus
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration import study
    from myrmidon.orchestration.continuation import Report, State, _collect

    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, '42', JobSpec(argv=['engine'], cwd=str(ws.root)))
    monkeypatch.setattr(ws_ctx.backend, 'poll',
                        lambda *args: JobStatus(state=JobState[polled]))
    def fail(*args, **kwargs):
        raise OSError('status filesystem unavailable')
    monkeypatch.setattr(study, 'write_status', fail)
    report = Report()
    _collect(ws_ctx, State(ws.state_dir / 'recovery.json', ''), report, REGISTRY)
    assert (store.get(job).state, report.running == [job], bool(report.collected),
            'STATUS_UPDATE_FAILED' in report.render()) == (
        JobState[polled], running, not running, True)


def test_a_study_opened_again_observes_an_ended_job_without_collecting_or_booking(
        ws_ctx, monkeypatch):
    """Opening a study sees a job end and leaves it to be collected; it books nothing and
    its mandate's approval stands."""
    from myrmidon.core.mandate import Mandate, approvals, record_approval, write_mandate
    from myrmidon.core.observation import JobState
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution.backend import JobSpec, JobStatus
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration.study import StudyOpenRequest, open_study

    ws = ws_ctx.workspace
    mandate = write_mandate(ws, Mandate(question="Measure motion", status="ready"))
    record_approval(ws, mandate, approver="researcher", via="terminal")
    signed = approvals(ws)
    submission = ProvenanceEvent(tool="script_run", mandate=mandate.digest)
    ws.ledger.append(submission)
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, "42", JobSpec(argv=["engine"], cwd=ws.root),
                    meta={"kind": "script", "event_id": submission.event_id,
                          "mandate": mandate.digest})
    store.update(job, JobState.RUNNING)

    def never(*args, **kwargs):
        raise AssertionError("opening a study submits nothing")

    monkeypatch.setattr(ws_ctx.backend, "submit", never)
    recorded = []
    # each opening meets the job as the scheduler then has it: an opening is recorded when it
    # follows another event or saw the job change state, never as a repeat of the one before
    for polled in (JobState.RUNNING, JobState.RUNNING, JobState.COMPLETED, JobState.COMPLETED):
        monkeypatch.setattr(ws_ctx.backend, "poll",
                            lambda *a, polled=polled, **k: JobStatus(state=polled, exit_code=0))
        ws_ctx.workspace = None
        opened = open_study(ws_ctx, StudyOpenRequest(path=str(ws.root)))
        recorded.append((opened.ok, opened.record))
    seen = store.get(job)
    assert (recorded, seen.state, seen.meta["refresh_status"],
            bool(seen.meta.get("collected"))) == (
        [(True, True), (True, False), (True, True), (True, False)], JobState.COMPLETED,
        "observed", False)
    assert ([ev.tool for ev in ws.ledger.events()],
            [ev for ev in ws.ledger.events()
             if f"collects:{submission.event_id}" in ev.knowledge_refs],
            approvals(ws), len(store.list())) == (
        ["study_create", "mandate_approve", "script_run", "study_open", "study_open"], [],
        signed, 1)


def test_doctor_states_the_warning_an_available_engine_carries(ctx):
    from myrmidon.core.observation import model_view
    from myrmidon.orchestration.study import DoctorRequest, check_doctor

    ctx.engines["gromacs"] = ctx.engines["gromacs"].model_copy(
        update={"available": True, "hint": "built without an MPI library"})

    shown = model_view(check_doctor(ctx, DoctorRequest()))["data"]

    assert "gromacs" in shown["engines"] and "gromacs" not in shown.get("missing", {})
    assert shown["engine_environment"]["gromacs"]["hint"] == "built without an MPI library"


def _recorded(ws, calls):
    """Each (tool, params, ok, result, record) appended as a ledger call, a partition's
    record written beside its QM input as its output; a record given as text replaces the
    file after the call, as another partition into that stage would."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    for i, (tool, params, ok, result, record) in enumerate(calls, 1):
        outputs = []
        if record is not None:
            path = ws.root / "qmmm" / f"cpmd.inp.{i}.myrmidon.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(record if isinstance(record, dict) else {}))
            outputs = [ArtifactRef.from_path(path, "provenance", root=ws.root)]
            if isinstance(record, str):
                path.write_text(record)
        ws.ledger.append(ProvenanceEvent(event_id=f"ev-{i}", tool=tool, params=params, ok=ok,
                                         result=result, outputs=outputs))


_SELECTED = {"result_type": "structure_preparation", "phase": "selected", "chains": ["A"],
             "kept": {"HOH": 12, "ZN": 1}}
_BOUNDARY = [{"core": "protein A:12 CB", "cap": "protein A:12 CA"}]
_CUT = {"charge": 0, "multiplicity": 1, "mm_remaining_charge": -0.1,
        "mm_residue_remainders": [{"residue": "A:LYS12", "atoms": [180, 181], "charge": -0.1}]}


# (the calls a study's ledger records, the chemical state read from them): the latest
# selection's residue states, chains and kept heteroatoms; the latest build, a rebox changing
# only its box; each ligand's and each stage's latest state; a partition's record read only
# while it is the file the call wrote; failed calls and previews read past
@pytest.mark.parametrize("calls,expected", [
    ([], {}),
    ([("structure_select", {"chains": ["A"], "mutations": ["A:HIS64->HIE"]}, True, None, None),
      ("structure_select", {"chains": ["A"], "keep": ["HOH"],
                            "mutations": ["A:GLU35->glh", "A:LEU99->ALA", "bad"]},
       True, _SELECTED, None)],
     {"polymer": {"chains_kept": ["A"], "retained_hetero": ["HOH", "ZN"], "event_id": "ev-2"},
      "residue_states": [
          {"label": "A:GLU35", "target_state": "GLH", "source_tool": "structure_select",
           "event_id": "ev-2"},
          {"label": "A:LEU99", "target_state": "ALA", "source_tool": "structure_select",
           "event_id": "ev-2"}]}),
    ([("system_build", {"structure": "select/protein.pdb", "forcefield": "amber99sb-ildn",
                        "water": "tip3p", "termini": {"A": {"start": "NH3+", "end": "COO-"}},
                        "disulfides": [["A:CYS6", "A:CYS12"]], "box_type": "cubic",
                        "neutralize": True, "concentration_mol_l": 0.15}, True, None, None),
      ("system_build", {"rebox_from": "md/confout.gro", "box_type": "dodecahedron",
                        "neutralize": True}, True, None, None)],
     {"polymer": {"forcefield": "amber99sb-ildn", "water": "tip3p",
                  "termini": {"A": {"start": "NH3+", "end": "COO-"}},
                  "disulfides": [["A:CYS6", "A:CYS12"]], "box_type": "dodecahedron",
                  "neutralize": True, "concentration_mol_l": 0.15, "event_id": "ev-2"}}),
    ([("ligand_parametrize", {"structure": "select/JZ4.pdb", "smiles": "Cc1ccc(O)cc1",
                              "net_charge": 0, "atom_types": "gaff2", "charge_method": "bcc",
                              "by": "model"}, True, None, None),
      ("ligand_parametrize", {"structure": "select/JZ4.pdb", "smiles": "Cc1ccc([O-])cc1",
                              "ph": 10.5, "net_charge": -1, "atom_types": "gaff2",
                              "charge_method": "bcc", "by": "researcher"},
       True, {"result_type": "prepared_form", "molecule": "JZ4", "hydrogens": 7,
              "net_charge": -1, "mode": "smiles"}, None),
      ("ligand_parametrize", {"structure": "select/JZ4.pdb", "net_charge": 1,
                              "preview": True}, True, None, None)],
     {"ligands": [{"label": "JZ4", "net_charge": -1, "ph": 10.5, "smiles": "Cc1ccc([O-])cc1",
                   "atom_types": "gaff2", "charge_method": "bcc", "decided_by": "researcher",
                   "event_id": "ev-2"}]}),
    ([("qm_region", {"stage": "qmmm", "charge": 0, "multiplicity": 1,
                     "boundaries": _BOUNDARY}, True, None, _CUT)],
     {"quantum_partitions": [{
         "stage": "qmmm", "declared_charge": 0, "multiplicity": 1,
         "cut_bonds": [{"core": "protein A:12 CB", "cap": "protein A:12 CA"}],
         "mm_residue_remainders": _CUT["mm_residue_remainders"], "mm_remaining_charge": -0.1,
         "total_coupled_charge": -0.1, "event_id": "ev-1"}]}),
    ([("qm_region", {"stage": "qmmm", "multiplicity": 1}, True, None, json.dumps(_CUT))],
     {"quantum_partitions": [{"stage": "qmmm", "multiplicity": 1, "event_id": "ev-1"}]}),
    ([("structure_select", {"chains": ["A"], "mutations": ["A:HIS64->HIP"]}, False, None,
       None),
      ("qm_region", {"stage": "qmmm", "charge": 0}, False, None, _CUT),
      ("ligand_parametrize", {"structure": "select/JZ4.pdb"}, True, None, None)],
     {"ligands": [{"label": "JZ4", "event_id": "ev-3"}]}),
])
def test_chemical_state_is_read_from_the_ledgers_successful_calls(ws_ctx, calls, expected):
    from myrmidon.orchestration.chemical_state import harvest_chemical_state

    ws = ws_ctx.workspace
    _recorded(ws, calls)

    state = harvest_chemical_state(ws)

    assert (state.model_dump(exclude_defaults=True), state.is_empty()) == (expected,
                                                                          not expected)


def test_opening_a_study_states_its_chemical_state_once_it_has_one(ws_ctx):
    ws = ws_ctx.workspace
    empty = REGISTRY.call("study_open", ws_ctx, {})
    _recorded(ws, [("structure_select", {"chains": ["A"], "mutations": ["A:ASP25->ASH"]},
                    True, None, None)])

    opened = REGISTRY.call("study_open", ws_ctx, {})

    assert (empty.chemical_state, opened.chemical_state) == (None, {
        "polymer": {"chains_kept": ["A"], "event_id": "ev-1"},
        "residue_states": [{"label": "A:ASP25", "target_state": "ASH",
                            "source_tool": "structure_select", "event_id": "ev-1"}]})


def test_each_system_a_study_built_is_kept_with_the_residue_states_it_was_built_from(ws_ctx):
    """Two arms built from two selections are two systems, the latest still the polymer; a
    new box around one arm's solute is that arm's, by the topology it kept."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.chemical_state import harvest_chemical_state

    ws = ws_ctx.workspace

    def built(event_id, arm, **params):
        (ws.root / arm).mkdir(exist_ok=True)
        files = {"structure": ws.root / arm / f"{event_id}.gro",
                 "topology": ws.root / arm / "topol.top"}
        for path in files.values():
            path.write_text(event_id)
        ws.ledger.append(ProvenanceEvent(
            event_id=event_id, tool="system_build", params=params,
            outputs=[ArtifactRef.from_path(path, kind, root=ws.root)
                     for kind, path in files.items()]))

    for arm, state in (("prot", "LYS"), ("deprot", "LYN")):
        ws.ledger.append(ProvenanceEvent(event_id=f"select-{arm}", tool="structure_select",
                                         params={"mutations": [f"A:LYS12->{state}"]}))
        built(f"build-{arm}", arm, forcefield="amber99sb-ildn", water="tip3p",
              box_type="cubic")
    built("rebox-prot", "prot", rebox_from="prot/md.gro", topology="prot/topol.top",
          box_type="dodecahedron")

    state = harvest_chemical_state(ws)

    assert (state.polymer.event_id,
            [(b.event_id, b.topology, b.structure, b.box_type,
              [r.target_state for r in b.residue_states]) for b in state.systems]) == (
        "rebox-prot",
        [("rebox-prot", "prot/topol.top", "prot/rebox-prot.gro", "dodecahedron", ["LYS"]),
         ("build-deprot", "deprot/topol.top", "deprot/build-deprot.gro", "cubic", ["LYN"])])


def _donor_system(where, hydrogens, beside):
    """A donor carbon C4 bonded to ``hydrogens`` and the two atoms ``beside`` it, with a ring
    nitrogen, and an acceptor carbon in a second molecule 0.3 nm above the ring's plane, on
    the side of H41: the topology, the structure and the manifest read of them."""
    from myrmidon.core.manifest import Component, Correspondence, Manifest, TemplateAtom

    at = {"N1": (1.00, 1.24, 1.00), beside[0]: (0.88, 1.07, 1.00), "C4": (1.00, 1.00, 1.00),
          beside[1]: (1.12, 1.07, 1.00), "H41": (1.00, 0.94, 1.09), "H42": (1.00, 0.94, 0.91),
          "CS": (1.00, 0.85, 1.30)}
    donor = ["N1", beside[0], "C4", beside[1], *hydrogens]
    rows = [(1, "COF", name) for name in donor] + [(2, "SUB", "CS")]
    topology, structure = where / "topol.top", where / "conf.gro"
    topology.write_text(
        "[ moleculetype ]\nCOF 3\n[ atoms ]\n"
        + "".join(f"{i} x 1 COF {name} {i} 0.0 1.0\n" for i, name in enumerate(donor, 1))
        + "[ bonds ]\n1 2 1\n2 3 1\n3 4 1\n"
        + "".join(f"3 {i} 1\n" for i in range(5, len(donor) + 1))
        + "[ moleculetype ]\nSUB 3\n[ atoms ]\n1 x 1 SUB CS 1 0.0 1.0\n"
        "[ system ]\ndonor and acceptor\n[ molecules ]\nCOF 1\nSUB 1\n")
    structure.write_text(
        f"donor and acceptor\n{len(rows):5d}\n"
        + "".join(f"{res:5d}{resname:<5}{name:>5}{i:5d}" + "".join(f"{x:8.3f}" for x in at[name])
                  + "\n" for i, (res, resname, name) in enumerate(rows, 1))
        + "   3.00000   3.00000   3.00000\n")
    manifest = Manifest(
        n_atoms=len(rows), closure_verified=True,
        templates={"COF": [TemplateAtom(name=name, resname="COF", resnr=1, charge=0.0,
                                        element=name[0]) for name in donor],
                   "SUB": [TemplateAtom(name="CS", resname="SUB", resnr=1, charge=0.0,
                                        element="C")]},
        components=[Component(id="COF#1", molecule="COF", kind="cofactor", index=1, start=1,
                              atoms_per_copy=len(donor), charge=0.0),
                    Component(id="SUB#1", molecule="SUB", kind="ligand", index=1,
                              start=len(donor) + 1, atoms_per_copy=1, charge=0.0)],
        groups={"cofactor": ["COF#1"], "substrate": ["SUB#1"]},
        correspondence={"structure": Correspondence(status="verified"),
                        "deposit": Correspondence(status="absent")})
    return topology, structure, manifest


_RING = ("C3", "C5")
_PLANE = ["cofactor C3", "cofactor C5", "cofactor N1"]

# (the donor carbon's hydrogens, the two atoms beside it, what the roles state beyond a
# hydride from C4 to the acceptor; the refusal's reason, else the hydrogen transferred, the
# donor's other hydrogens and the side of the donor plane the acceptor faces). A reduced
# dihydropyridine carbon gives the hydrogen facing the acceptor; an oxidized one, bonded to
# one hydrogen and two carbons, gives none as a hydride, though it relays a proton, and a
# carbon between two oxygens is left to its one hydrogen
ROLES = [
    (["H41", "H42"], _RING, {"donor_plane": _PLANE}, (None, 5, [6], 1)),
    (["H41", "H42"], _RING, {"donor_plane": [_PLANE[1], _PLANE[0], _PLANE[2]]},
     (None, 5, [6], -1)),
    (["H41", "H42"], _RING, {"proton": "cofactor H42"}, (None, 6, [5], None)),
    (["H41"], _RING, {}, ("oxidized_or_unsaturated_carbon_donor", None, None, None)),
    (["H41"], _RING, {"kind": "proton_relay"}, (None, 5, [], None)),
    (["H41"], ("O1", "O2"), {}, (None, 5, [], None)),
    ([], _RING, {}, ("missing_transferable_hydrogen", None, None, None)),
    ([], _RING, {"kind": "nucleophilic_attack"}, (None, None, [], None)),
    (["H41", "H42"], _RING, {"proton": "cofactor N1"},
     ("proton_not_bonded_to_donor", None, None, None)),
    (["H41", "H42"], _RING, {"acceptor": "substrate CX"},
     ("endpoint_unresolved", None, None, None)),
]


@pytest.mark.parametrize("hydrogens,beside,stated,expected", ROLES)
def test_reaction_roles_resolve_to_the_hydrogen_the_topology_bonds_to_the_donor(
        ctx, tmp_path, hydrogens, beside, stated, expected):
    from myrmidon.core.simulation import ReactionRoleSpec
    from myrmidon.orchestration.chemical_state import resolve_reaction_roles

    topology, structure, manifest = _donor_system(tmp_path, hydrogens, beside)

    found = resolve_reaction_roles(ctx, topology, structure, manifest, ReactionRoleSpec(
        **{"kind": "hydride_transfer", "donor": "cofactor C4", "acceptor": "substrate CS",
           **stated}))

    refused = getattr(found, "id", None)
    assert (refused, getattr(found, "details", {}).get("reason"),
            getattr(found, "transferable_hydrogen", None),
            getattr(found, "spectator_hydrogens", None),
            getattr(found, "reacting_face", None)) == (
        "REACTION_ROLE_UNRESOLVED" if expected[0] else None, *expected)
