"""energy_term reads one term by the label the energy file gives it, as gmx energy answered
(tests/fixtures/gromacs/README.md)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from myrmidon.analysis.energy import energy_term

GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"


@pytest.fixture
def call(ws_ctx):
    """A measuring call naming a run's energy file."""
    stage = ws_ctx.workspace.stage("run")
    (stage / "md.edr").write_bytes(b"energy file")
    return SimpleNamespace(_series="", energy_file="01_run/md.edr")


@pytest.fixture
def spaced(ws_ctx, engine, call):
    """gmx energy given a spaced name: nothing selected, its menu on stderr."""
    engine.answer("gromacs", "energy", returncode=1,
                  stderr=(GMX / "energy_spaced_term.err").read_text())
    return energy_term(ws_ctx, call, "Total Energy")


def test_a_term_the_energy_file_does_not_hold_is_said(spaced):
    assert (spaced.ok, "ENERGY_TERM_ABSENT" in {f.id for f in spaced.notes}) == (False, True)


def test_the_labels_the_energy_file_offers_come_back(spaced):
    assert {"Total-Energy", "Kinetic-En.", "Potential"} <= set(spaced.available_terms)


def test_a_quantitys_own_term_is_what_gmx_energy_is_given(ws_ctx, engine, call):
    """A potential energy measured from a run's energy file asks gmx energy for its
    Potential (energy_potential.xvg is what it wrote)."""
    from dataclasses import replace

    from myrmidon.analysis.measure import MeasurementSpec, execute_measurement

    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_potential.xvg"})
    execute_measurement(replace(ws_ctx, process=engine), MeasurementSpec(
        property="potential_energy", energy_file=call.energy_file))
    assert [stdin for _, a, stdin in engine.calls if a[1] == "energy"] == ["Potential\n\n"]


#: the term menu gmx energy printed for an NPT run written with no energy groups
NPT_MENU = (GMX / "energy_npt_menu.err").read_text()


def _menu(*labels: str) -> str:
    """The recorded menu with ``labels`` after its own, numbered on as gmx energy does."""
    return NPT_MENU + "".join(f"{n:>3}  {label}\n" for n, label in enumerate(labels, start=50))


def _xvg(*legends: str) -> str:
    """Two frames of an .xvg gmx energy writes for ``legends``: column i holds i, then 10 i."""
    head = "".join(f'@ s{i} legend "{name}"\n' for i, name in enumerate(legends))
    columns = range(1, len(legends) + 1)
    return ('@    yaxis  label "(kJ/mol)"\n' + head
            + "0.0 " + " ".join(str(i) for i in columns) + "\n"
            + "1.0 " + " ".join(str(10 * i) for i in columns) + "\n")


def _pairs(*groups: str) -> list[str]:
    """The pair terms a run with the energy groups ``groups`` writes, in GROMACS's order."""
    return [f"{term}:{a}-{b}" for i, a in enumerate(groups) for b in groups[i:]
            for term in ("Coul-SR", "LJ-SR")]


def _read(ws_ctx, engine, call, name, labels, selected):
    """What the GROMACS reader of ``name`` finds in an energy file whose menu ends with
    ``labels``, gmx energy writing ``selected``."""
    from myrmidon.engines.gromacs.adapter import ADAPTER

    engine.answer("gromacs", "energy", returncode=1, stderr=_menu(*labels))
    engine.then("gromacs", "energy", writes={"-o": _xvg(*selected)})
    return ADAPTER.observable_reader(name).series(ws_ctx, call)


# (the release's label for the density-guided energy) -> the term gmx energy is asked for
@pytest.mark.parametrize("label", ["Dens.-fitting", "Density-fitting"])
def test_the_density_fitting_energy_is_read_by_the_label_the_release_gives_it(
        ws_ctx, engine, call, label):
    found = _read(ws_ctx, engine, call, "density_fitting", [label], [label.replace("-", " ")])
    assert (found.ok, found.series[""].values, engine.calls[-1][2]) == (
        True, [1.0, 10.0], f"{label}\n\n")


# (the energy groups the run was written with) -> the refusal, else the terms each quantity
# sums and the last frame of each
@pytest.mark.parametrize("groups,code,summed,last", [
    ((), "ENERGY_GROUPS_ABSENT", {}, {}),
    (("Protein", "LIG"), "",
     {"coulomb_sr": ["Coul-SR:Protein-LIG"], "lj_sr": ["LJ-SR:Protein-LIG"],
      "": ["Coul-SR:Protein-LIG", "LJ-SR:Protein-LIG"]},
     {"coulomb_sr": 10.0, "lj_sr": 20.0, "": 30.0}),
    # the solvent grompp groups as rest is not summed with the pair the run named
    (("Protein", "LIG", "rest"), "",
     {"coulomb_sr": ["Coul-SR:Protein-LIG"], "lj_sr": ["LJ-SR:Protein-LIG"],
      "": ["Coul-SR:Protein-LIG", "LJ-SR:Protein-LIG"]},
     {"coulomb_sr": 10.0, "lj_sr": 20.0, "": 30.0}),
    # a group whose own name holds a hyphen pairs with itself as any other does
    (("Protein", "non-Water", "SOL"), "",
     {"coulomb_sr": ["Coul-SR:Protein-non-Water", "Coul-SR:Protein-SOL",
                     "Coul-SR:non-Water-SOL"],
      "lj_sr": ["LJ-SR:Protein-non-Water", "LJ-SR:Protein-SOL", "LJ-SR:non-Water-SOL"],
      "": ["Coul-SR:Protein-non-Water", "LJ-SR:Protein-non-Water", "Coul-SR:Protein-SOL",
           "LJ-SR:Protein-SOL", "Coul-SR:non-Water-SOL", "LJ-SR:non-Water-SOL"],
      "interaction_energy Protein-non-Water": ["Coul-SR:Protein-non-Water",
                                               "LJ-SR:Protein-non-Water"],
      "interaction_energy Protein-SOL": ["Coul-SR:Protein-SOL", "LJ-SR:Protein-SOL"],
      "interaction_energy non-Water-SOL": ["Coul-SR:non-Water-SOL", "LJ-SR:non-Water-SOL"]},
     {"coulomb_sr": 90.0, "lj_sr": 120.0, "": 210.0,
      "interaction_energy Protein-non-Water": 30.0, "interaction_energy Protein-SOL": 70.0,
      "interaction_energy non-Water-SOL": 110.0}),
])
def test_interaction_energy_sums_the_pair_terms_between_different_energy_groups(
        ws_ctx, engine, call, groups, code, summed, last):
    found = _read(ws_ctx, engine, call, "interaction_energy", _pairs(*groups),
                  summed.get("", []))
    assert (found.code, found.summed_terms,
            {k: s.values[-1] for k, s in found.series.items()}) == (code, summed, last)
