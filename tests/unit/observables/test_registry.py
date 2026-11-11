import pytest

from myrmidon.observables.registry import measured_property, property_named


# (a property's name, the property it means): itself, or the one an alias names
@pytest.mark.parametrize("name,meant", [("min_distance", "min_distance"),
                                        ("mindist", "min_distance"), ("rmsd", "rmsd"),
                                        ("rg", "radius_of_gyration"), ("unknown", "unknown")])
def test_a_property_named_by_an_alias_is_the_one_meant(name, meant):
    assert property_named(name) == meant


# (a call's parameters, the property it measures): named, or by the file only one reads
@pytest.mark.parametrize("params,meant", [
    ({"property": "rmsd"}, "rmsd"), ({"metric": "mindist"}, "min_distance"),
    ({"edr": "md.edr"}, "energy_terms"), ({"data": "rmsd.xvg"}, "settling"),
    ({"forces": "rerun.trr"}, "force_rmse"), ({}, "")])
def test_a_calls_property_is_the_one_its_parameters_name(params, meant):
    assert measured_property(params) == meant
