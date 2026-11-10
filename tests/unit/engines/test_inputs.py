import pytest

from myrmidon.engines.inputs import stage_output
from myrmidon.errors import MyrmidonError

# (what an output is named, the file it is written to): the file name, into the tool's own
# stage, whatever directory the call names with it
WRITTEN = [("em.tpr", "01_em/em.tpr"), ("01_em/em.tpr", "01_em/em.tpr"),
           ("02_nvt/em.tpr", "01_em/em.tpr"), ("a/01_em/em.tpr", "01_em/em.tpr"),
           ("held.gro", "01_em/held.gro")]


@pytest.mark.parametrize("name,written", WRITTEN)
def test_an_output_is_written_into_the_tools_own_stage(tmp_path, name, written):
    (tmp_path / "01_em").mkdir()
    (tmp_path / "01_em" / "held.gro").write_text("")
    assert stage_output(tmp_path / "01_em", name) == tmp_path / written


# an output never leaves the stage, nor goes through another directory onto a file the stage
# already holds
@pytest.mark.parametrize("name", ["..", "02_nvt/held.gro"])
def test_an_output_outside_the_stage_or_onto_a_held_file_is_refused(tmp_path, name):
    (tmp_path / "01_em").mkdir()
    (tmp_path / "01_em" / "held.gro").write_text("")
    with pytest.raises(MyrmidonError):
        stage_output(tmp_path / "01_em", name)
