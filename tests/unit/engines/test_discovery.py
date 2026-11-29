"""What this machine can run, as discovery reports it (engines/discovery.py)."""

from pathlib import Path

import pytest

from myrmidon.config import MyrmidonConfig
from myrmidon.engines import discovery
from myrmidon.engines.process import Completed

#: VMD's text-mode start, cut to the lines discovery reads
VMD_BANNER = "Info) VMD for LINUXAMD64, version 1.9.4a57 (April 27, 2022)\n"


@pytest.mark.parametrize("on_path,vmd_renderers,renderers", [
    ({"vmd", "povray"}, "snapshot POV3 Tachyon", {"vmd"}),
    ({"vmd"}, "snapshot POV3 TachyonInternal", {"vmd"}),
    # VMD that can only write a POV-Ray scene draws nothing without povray to finish it
    ({"vmd"}, "snapshot POV3 Tachyon", set()),
    ({"chimerax"}, "", {"chimerax"}),
    ({"chimerax", "vmd", "povray"}, "POV3", {"chimerax", "vmd"}),
    ({"povray"}, "", set()),
])
def test_viz_capability_follows_vmd_or_chimerax(monkeypatch, on_path, vmd_renderers, renderers):
    answers = {"vmd": VMD_BANNER + f"renderers: {vmd_renderers}\n",
               "chimerax": "ChimeraX version: 1.12\n"}
    monkeypatch.setattr(discovery, "_which", lambda b: f"/opt/{b}" if b in on_path else None)
    monkeypatch.setattr(discovery.process, "run", lambda ctx, engine, argv, **kw: Completed(
        argv, 0 if engine in answers else 1, answers.get(engine, "")))

    found = discovery.discover(MyrmidonConfig())

    assert ({n for n in ("chimerax", "vmd") if found[n].available}, found["viz"].available,
            bool(found["viz"].hint)) == (renderers, bool(renderers), not renderers)


MIMICPY_HELP = (Path(__file__).parents[2] / "fixtures" / "mimicpy" / "help.out").read_text()


# (what `mimicpy -h` answered, its exit status) -> (available, the force-matching subcommands)
@pytest.mark.parametrize("stdout,code,found", [
    (MIMICPY_HELP, 0, (True, ["compare-top", "fitlj", "fm", "fmcheck", "json2h5"])),
    ("", 1, (False, [])),
])
def test_mimicpy_lists_the_subcommands_its_help_names(monkeypatch, stdout, code, found):
    monkeypatch.setattr(discovery, "_which", lambda b: f"/opt/{b}")
    monkeypatch.setattr(discovery.process, "run",
                        lambda ctx, engine, argv, **kw: Completed(argv, code, stdout))

    info = discovery.find_mimicpy(MyrmidonConfig())

    fitting = {"json2h5", "fmcheck", "fm", "compare-top", "fitlj"}
    assert (info.available, sorted(fitting & set(info.subcommands))) == found
