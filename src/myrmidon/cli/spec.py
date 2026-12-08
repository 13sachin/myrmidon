"""The study spec at a terminal: a starting spec written, its fields checked, and its table
shown."""

from __future__ import annotations

from pathlib import Path

import typer

from myrmidon.cli._app import PANEL_WORK, app, tool_context

spec_app = typer.Typer(help="A study spec (spec.yaml): start one, check it, show its fields.",
                       no_args_is_help=True)
app.add_typer(spec_app, name="spec", rich_help_panel=PANEL_WORK)

SPEC_HELP = "the spec file (default: spec.yaml here)"

#: a starting spec of each design, every value one to replace with the study's own
TEMPLATES = {
    "site": """\
schema: 1
aim: Which oxygens hold the magnesium of the resting active site?   # prose: compiles to nothing
system:
  source: {pdb: 2CHE}               # or {structure: x.pdb}, or {files: {structure, topology}}
  keep:                             # what of the deposit is built; the rest is discarded
    chains: [A]
    hetero: ["A:MG130"]             # ions and cofactors, kept with the polymer
    waters: ["A:HOH131"]
  states:                           # protonation forms, ion charges, ligand molecules
    "A:ASP57": {form: ASP}
    "A:MG130": {charge: 2, multiplicity: 1}
  model:
    force_field: amber99sb-ildn
    water: tip3p
    box: {shape: cubic, clearance_nm: 1.2}
    ions: {neutralise: true, salt_molar: 0.15}
  conditions: {temperature_k: 300, pressure_bar: 1}
design:
  kind: site
  state: resting
  primary: shell                    # the measurement the answer is read from
  site: {metal: "A:MG130", residues: ["A:ASP57"]}
method:
  preset: blyp_mt                   # a published QM method
  region:
    residues: ["A:ASP57"]
    hetero: ["A:MG130"]
    waters: ["A:HOH131"]
    cuts: sidechain                 # residues cut at C-alpha to C-beta
sampling:
  classical: {equilibration_ps: 200}
  coupled: {production_ps: 1.0}
measure:
  shell:
    quantity: donor_occupancy       # the fraction of frames each donor atom is within the cutoff
    of: "A:MG130:MG"
    candidates: {element: O, groups: [protein]}
    distance: {cutoff_angstrom: 2.8}
    identity: atom
    over: coupled_production
budget: {ceiling_core_h: 500, reruns: 1, model_fixes: 2}
""",
    "comparison": """\
schema: 1
aim: Does QM/MM polarisation shorten the Asp189-benzamidine salt bridge, against classical MM?
system:
  source: {pdb: 3PTB}
  keep:
    chains: [A]
    ligands: ["A:BEN1"]             # organic ligands, each parametrised on its own
    hetero: ["A:CA480"]
  states:
    "A:ASP189": {form: ASP}
    "A:CA480": {charge: 2, multiplicity: 1}
    "A:BEN1": {smiles: "NC(=[NH2+])c1ccccc1", net_charge: 1, atom_types: gaff2, charge_method: bcc}
  model:
    force_field: amber99sb-ildn
    water: tip3p
    box: {shape: cubic, clearance_nm: 1.2}
    ions: {neutralise: true, salt_molar: 0.15}
  conditions: {temperature_k: 300, pressure_bar: 1}
design:
  kind: comparison
  mode: classical_baseline          # or chemical_state, arms {<arm>: {states: {...}}, ...}
  arms: [qmmm, mm]
  contrast: qmmm_minus_mm
  primary: salt_bridge
  expected_sign: negative
  meaningful_effect: 0.05
  starts: 1
  allow_followup_start: true        # the agent may add a second start when the contrast is unclear
  hypothesis: Polarisation in the pocket shortens the amidinium-carboxylate hydrogen bonds.
  competing_explanation: Thermal fluctuation of one pocket conformer spans the difference.
method:
  preset: blyp_mt
  region:
    residues: ["A:ASP189"]
    ligands: ["A:BEN1"]
    cuts: sidechain
    charge: 0
    multiplicity: 1
sampling:
  classical: {equilibration_ps: 100, production_ps: 100}
  coupled: {production_ps: 0.25, reference_frames: 30}   # forces of 30 frames, to calibrate
measure:
  salt_bridge:
    quantity: pair_distance
    pairs:
      n1_od1: ["BEN:N1", "A:ASP189:OD1"]
      n2_od2: ["BEN:N2", "A:ASP189:OD2"]
    over: each_arm
budget: {ceiling_core_h: 300, reruns: 1, model_fixes: 2}
""",
}


def _read(path: str):
    from myrmidon.core.study_spec import SPEC_FILE, read_spec
    from myrmidon.errors import MyrmidonError

    try:
        return read_spec(Path(path or SPEC_FILE))
    except MyrmidonError as exc:
        typer.echo(f"✗ {exc}")
        raise typer.Exit(1) from None


@spec_app.command("new")
def spec_new(kind: str = typer.Argument(..., help=f"the design: {', '.join(TEMPLATES)}"),
             path: str = typer.Argument("", help=SPEC_HELP)) -> None:
    """Write a starting spec of a design, each value one to replace with the study's own;
    an existing file is kept."""
    target = Path(path or "spec.yaml")
    if kind not in TEMPLATES:
        typer.echo(f"✗ no starting spec of a {kind} design; there are {', '.join(TEMPLATES)}")
        raise typer.Exit(2)
    if target.exists():
        typer.echo(f"✗ {target} exists; name another file")
        raise typer.Exit(1)
    target.write_text(TEMPLATES[kind])
    typer.echo(f"✓ {target}: edit it, then `myrmidon spec check {target}`")


@spec_app.command("check")
def spec_check(path: str = typer.Argument("", help=SPEC_HELP)) -> None:
    """Check the spec without building anything: each field it states wrongly, each value
    nobody decided, each design, measurement or lock this harness cannot bind yet."""
    from myrmidon.orchestration.spec import spec_problems

    problems = spec_problems(_read(path))
    for problem in problems:
        typer.echo(f"✗ {problem}")
    if not problems:
        typer.echo("✓ the spec compiles: `myrmidon workflow --spec` builds it")
    raise typer.Exit(1 if problems else 0)


@spec_app.command("show")
def spec_show(path: str = typer.Argument("", help=SPEC_HELP),
              workspace: str = typer.Option("", "--study", help="the study whose decisions "
                                            "say who chose each field (default: active)")
              ) -> None:
    """The spec's fields: each value, who decided it, the basis, and the locks."""
    from myrmidon.orchestration.spec import render_rows, spec_rows

    spec = _read(path)
    ctx = tool_context(workspace)
    typer.echo(render_rows(spec_rows(ctx if ctx.workspace else None, spec)))
