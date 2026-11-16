from myrmidon.engines.mimic.layout import resolve_layout


def test_coupled_layout_keeps_unread_cell_and_cutoff():
    result = resolve_layout(8, {"cell_bohr": "invalid", "cutoff_ry": "invalid"})
    assert {f.details["section"] for f in result.findings} == {"cell_bohr", "cutoff_ry"}


def test_a_mesh_with_fewer_planes_than_cores_caps_the_ranks_at_one_thread_each():
    """A QM cell 19.6 bohr along x at 70 Ry has 108 planes there (REAL SPACE MESH of a real
    run): of 128 cores, 108 CPMD ranks of one thread, and the rest idle."""
    layout = resolve_layout(128, {"cell_bohr": "19.6 25.48 27.44", "cutoff_ry": 70,
                                  "atoms": 1931})
    assert (layout.ntasks, layout.cpus_per_task) == (108, 1)
