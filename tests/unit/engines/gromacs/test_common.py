"""extract_energy_series: an energy file's terms as gmx energy writes them, or as a simulated
run states them beside its file."""

from pathlib import Path

import pytest

from myrmidon.core.tool import ToolContext
from myrmidon.engines.discovery import EngineInfo
from myrmidon.engines.gromacs.common import extract_energy_series

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def _gmx(engine) -> ToolContext:
    return ToolContext(engines={"gromacs": EngineInfo(name="gromacs", path="gmx",
                                                      available=True)}, process=engine)


def test_an_energy_files_terms_are_extracted_with_gmx_energy(tmp_path, engine):
    (tmp_path / "md.edr").write_bytes(b"energy file")
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_total.xvg"})
    xvg, done = extract_energy_series(_gmx(engine), tmp_path / "md.edr", ["Total-Energy"],
                                     tmp_path)
    assert (done.returncode, xvg.read_text()) == (0, (GMX / "energy_total.xvg").read_text())


def test_a_simulated_runs_energy_file_is_read_from_what_it_stated(tmp_path, engine):
    from myrmidon.engines.synthetic import mark

    (tmp_path / "md.edr").write_bytes(b"energy file")
    mark(tmp_path / "md.edr", terms={"Potential": [-1.0, -2.0]}, time_ps=[0.0, 1.0])
    xvg, _ = extract_energy_series(_gmx(engine), tmp_path / "md.edr", ["potential"], tmp_path)
    assert ('@ s0 legend "Potential"' in xvg.read_text(), engine.calls) == (True, [])


def test_atom_count_retains_unread_structure_header(tmp_path):
    from myrmidon.engines.gromacs.common import _atoms_in

    path = tmp_path / "system.gro"
    path.write_text("structure\ninvalid\n")
    result = _atoms_in(path)
    assert (result.value, result.unread[0].section) == (None, "atom_count")


def test_atom_count_reports_unsupported_format(tmp_path):
    from myrmidon.engines.gromacs.common import _atoms_in

    result = _atoms_in(tmp_path / "system.unknown")
    assert (result.value, result.unread[0].reason) == (None, "unsupported atom-count format")


def test_bonded_structure_keeps_atom_count_failure_without_running_engine(ws_ctx, tmp_path):
    from myrmidon.engines.gromacs.common import bonded_structure

    path = tmp_path / "system.gro"
    path.write_text("structure\ninvalid\n")
    result = bonded_structure(ws_ctx, tmp_path / "run.tpr", path, tmp_path / "bonded.pdb")
    assert (result.value, result.unread[0].section, ws_ctx.process.calls) == (
        None, "atom_count", [])


@pytest.mark.parametrize('suffix', ['.pdb', '.ent'])
def test_bonded_structure_converts_readable_pdb_atoms(tmp_path, engine, suffix):
    from myrmidon.engines.gromacs.common import bonded_structure

    recorded = GMX / 'trjconv_conect_acetone_alone.pdb'
    structure = tmp_path / f'input{suffix}'
    structure.write_bytes(recorded.read_bytes())
    output = tmp_path / 'bonded.pdb'
    engine.answer('gromacs', 'trjconv', writes={'-o': recorded})
    result = bonded_structure(_gmx(engine), tmp_path / 'run.tpr', structure, output)
    assert result.value == output and result.unread == []
    assert output.read_bytes() == recorded.read_bytes()
    argv = engine.argv('gromacs', 'trjconv')[0]
    assert argv[argv.index('-f') + 1] == str(structure) and '-conect' in argv


def test_bonded_structure_preserves_malformed_pdb_evidence(tmp_path, engine):
    from myrmidon.engines.gromacs.common import bonded_structure

    structure = tmp_path / 'input.pdb'
    structure.write_text('ATOM  invalid record\n')
    result = bonded_structure(_gmx(engine), tmp_path / 'run.tpr', structure,
                              tmp_path / 'bonded.pdb')
    assert result.value is None and engine.calls == []
    assert result.unread[0].section == 'ATOM'
    assert result.unread[0].first_row == 'ATOM  invalid record'


def test_bonded_structure_refuses_pdb_serial_overflow(tmp_path, engine):
    from myrmidon.engines.gromacs.common import bonded_structure

    row = next(line for line in (GMX / 'trjconv_conect_acetone_alone.pdb').read_text().splitlines()
               if line.startswith('ATOM'))
    structure = tmp_path / 'input.pdb'
    structure.write_text((row + '\n') * 100_000)
    result = bonded_structure(_gmx(engine), tmp_path / 'run.tpr', structure,
                              tmp_path / 'bonded.pdb')
    assert result.value is None and engine.calls == []
    assert result.unread[0].reason == 'atom count exceeds PDB serial capacity'


def test_an_energy_files_terms_are_its_menu_as_gmx_energy_lists_it(ws_ctx, engine):
    from dataclasses import replace

    from myrmidon.engines.gromacs.common import energy_terms

    (ws_ctx.workspace.root / "md.edr").write_bytes(b"energy file")
    engine.answer("gromacs", "energy", returncode=1,
                  stderr=(GMX / "energy_npt_menu.err").read_text())
    terms = energy_terms(replace(ws_ctx, process=engine), ws_ctx.workspace.root / "md.edr")
    assert ({"Density", "Volume", "T-Water_and_ions"} <= set(terms.value), terms.unread) == (
        True, [])


def test_a_simulated_runs_energy_terms_are_what_it_stated(ws_ctx, engine):
    from myrmidon.engines.gromacs.common import energy_terms
    from myrmidon.engines.synthetic import mark

    edr = ws_ctx.workspace.root / "md.edr"
    edr.write_bytes(b"energy file")
    mark(edr, terms={"Potential": [-1.0], "Density": [1000.0]}, time_ps=[0.0])
    assert energy_terms(ws_ctx, edr).value == ["Potential", "Density"]
