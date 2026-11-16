from pathlib import Path

import pytest

from myrmidon.analysis.energy import energy_menu
from myrmidon.engines.gromacs.adapter import ADAPTER, OBSERVABLE_READERS

#: the term menu gmx energy printed for an NPT run's energy file (gromacs/README.md)
NPT_MENU = (Path(__file__).parents[3] / "fixtures" / "gromacs" / "energy_npt_menu.err").read_text()


@pytest.mark.parametrize("name", list(OBSERVABLE_READERS))
def test_each_energy_quantity_the_adapter_declares_is_read_from_the_recorded_file(name):
    """Its term is a label a real run's energy file offers, which gmx energy selects by."""
    reader = ADAPTER.observable_reader(name)
    assert (reader.reads, reader.term in energy_menu(NPT_MENU)) == ("energy", True)


def test_a_property_no_energy_term_states_has_no_reader():
    assert ADAPTER.observable_reader("dipole_moment") is None
