import pytest

from myrmidon.engines.gromacs.adapter import ADAPTER


# (an observable's property, what of a classical run states it, the terms it is read from)
@pytest.mark.parametrize("name,reads,terms", [
    ("thermodynamics", "energy", ("Temperature", "Pressure", "Density", "Potential")),
    ("energy_drift", "energy", ("Conserved-En.",)),
])
def test_a_classical_runs_energy_file_states_the_property_by_its_terms(name, reads, terms):
    reader = ADAPTER.observable_reader(name)
    assert (reader.reads, reader.terms) == (reads, terms)


def test_a_property_no_energy_term_states_has_no_reader():
    assert ADAPTER.observable_reader("dipole") is None
