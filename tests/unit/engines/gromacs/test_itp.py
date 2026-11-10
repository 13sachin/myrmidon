from pathlib import Path

from myrmidon.engines.gromacs.itp import molecule_layout

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def test_a_preprocessed_topology_lays_out_each_molecule_with_its_count_and_atoms():
    text = (GMX / "grompp_pp_trpcage_posres.top").read_text()
    assert molecule_layout(text) == [("Protein_chain_A", 1, 304), ("SOL", 1876, 3), ("CL", 1, 1)]
