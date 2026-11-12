import pytest

from myrmidon.engines.facts import system_facts

TOPOLOGY = '#include "amber99sb-ildn.ff/forcefield.itp"\n[ system ]\nx\n[ molecules ]\n'
CPMD_INPUT = ("&SYSTEM\n CELL ABSOLUTE\n  20.0 21.0 22.0 0 0 0\n CUTOFF\n  70.0\n"
              " CHARGE\n  0\n&END\n\n&MIMIC\n OVERLAPS\n  1\n  2 1 1 1\n&END\n\n"
              "&ATOMS\n*C_MT_BLYP.psp\n LMAX=P\n 1\n 1.0 2.0 3.0\n&END\n")


@pytest.fixture
def files(tmp_path):
    (tmp_path / "system.top").write_text(TOPOLOGY)
    (tmp_path / "cpmd.inp").write_text(CPMD_INPUT)
    return {"topology": tmp_path / "system.top", "cpmd_input": tmp_path / "cpmd.inp"}


# (the fact, its value): the union of what each file's engine reads from it
@pytest.mark.parametrize("key,value", [("forcefield", "amber99sb-ildn"), ("qm_atoms", "1"),
                                       ("cell_bohr", "20.0 21.0 22.0"), ("cutoff_ry", "70.0"),
                                       ("&SYSTEM/CHARGE", "0")])
def test_a_systems_facts_are_read_by_the_engine_each_file_belongs_to(files, key, value):
    assert system_facts(files)[key].value == value


def test_a_qm_regions_atoms_are_a_fact_of_its_input(files):
    assert "1.0 2.0 3.0" in system_facts(files)["&ATOMS"].value


def test_the_facts_asked_by_rule_are_those_alone(files):
    assert set(system_facts({"cpmd_input": files["cpmd_input"]}, rules={"qm_size"})) == {
        "qm_atoms", "cell_bohr", "cutoff_ry"}


def test_a_logs_statement_of_a_property_is_the_quantity_its_reader_names(ws_ctx):
    import shutil
    from pathlib import Path

    from myrmidon.engines.facts import log_statement
    from myrmidon.engines.mimic.adapter import ADAPTER

    log = ws_ctx.workspace.stage("run") / "cpmd.out"
    shutil.copy(Path(__file__).parents[2] / "fixtures" / "cpmd" / "mimic_nve_finished.out", log)
    stated = log_statement(ws_ctx, log, "thermodynamics",
                           ADAPTER.observable_reader("thermodynamics")).quantities[0]
    assert (stated.name, stated.unit, set(stated.statistics)) == (
        "ionic temperature", "K", {"mean", "sd", "final"})


def test_a_logs_statement_counts_the_steps_it_is_over(ws_ctx):
    import shutil
    from pathlib import Path

    from myrmidon.engines.facts import log_statement
    from myrmidon.engines.mimic.adapter import ADAPTER
    from myrmidon.engines.mimic.diagnostics import parse_cpmd_series

    log = ws_ctx.workspace.stage("run") / "cpmd.out"
    shutil.copy(Path(__file__).parents[2] / "fixtures" / "cpmd" / "mimic_nve_finished.out", log)
    found = log_statement(ws_ctx, log, "thermodynamics",
                          ADAPTER.observable_reader("thermodynamics"))
    assert found.frames == len(parse_cpmd_series(log.read_text()))
