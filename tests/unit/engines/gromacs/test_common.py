"""extract_energy_terms: an energy file's terms as gmx energy writes them, or as a simulated
run states them beside its file."""

from pathlib import Path

from myrmidon.core.tool import ToolContext
from myrmidon.engines.discovery import EngineInfo
from myrmidon.engines.gromacs.common import extract_energy_terms

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def _gmx(engine) -> ToolContext:
    return ToolContext(engines={"gromacs": EngineInfo(name="gromacs", path="gmx",
                                                      available=True)}, process=engine)


def test_an_energy_files_terms_are_extracted_with_gmx_energy(tmp_path, engine):
    (tmp_path / "md.edr").write_bytes(b"energy file")
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_total.xvg"})
    xvg, done = extract_energy_terms(_gmx(engine), tmp_path / "md.edr", ["Total-Energy"],
                                     tmp_path)
    assert (done.returncode, xvg.read_text()) == (0, (GMX / "energy_total.xvg").read_text())


def test_a_simulated_runs_energy_file_is_read_from_what_it_stated(tmp_path, engine):
    from myrmidon.engines.synthetic import mark

    (tmp_path / "md.edr").write_bytes(b"energy file")
    mark(tmp_path / "md.edr", terms={"Potential": [-1.0, -2.0]}, time_ps=[0.0, 1.0])
    xvg, _ = extract_energy_terms(_gmx(engine), tmp_path / "md.edr", ["potential"], tmp_path)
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
