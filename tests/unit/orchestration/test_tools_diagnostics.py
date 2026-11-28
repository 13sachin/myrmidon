"""doctor names the engines this machine has, where they are and their data."""


def test_doctor_exposes_engine_locations_and_force_fields(ctx, tmp_path):
    from myrmidon.core.observation import model_view
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.discovery import EngineInfo

    data = tmp_path / "top"
    data.mkdir()
    (data / "amber.ff").mkdir()
    (data / "charmm.ff").mkdir()
    (data / "ignored.ff").write_text("not a force-field directory")
    ctx.engines = {"gromacs": EngineInfo(name="gromacs", available=True,
                                       path="/opt/bin/gmx", version="2021.6", data_dir=str(data))}
    obs = REGISTRY.call("doctor", ctx, {})
    found = model_view(obs)["data"]["engine_environment"]["gromacs"]
    assert found["executable"] == "/opt/bin/gmx"
    assert found["version"] == "2021.6"
    assert found["data_dir"] == str(data)
    assert found["force_fields"] == ["amber.ff", "charmm.ff"]
    assert found["force_fields_status"] == "checked"
