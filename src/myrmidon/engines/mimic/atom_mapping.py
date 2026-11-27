"""Exact one-client OVERLAPS identity, ordered by explicit QM target IDs."""

from myrmidon.engines.mimic.cpmd_values import value_line
from myrmidon.engines.reading import Reading


def qm_atom_order(sections: dict[str, list[str]], n_qm: int,
                  n_mm: int) -> Reading[list[int]]:
    """Read the bijection from flattened ATOMS positions to original global MM IDs."""
    result: Reading[list[int]] = Reading([])
    try:
        mimic = [line.strip() for line in sections.get("MIMIC", []) if line.strip()]
        for key in ("OVERLAPS", "PATHS"):
            if sum(line.upper() == key for line in mimic) != 1:
                raise ValueError(f"source needs one unambiguous {key}")
        if value_line(sections, "MIMIC", "PATHS") != "1":
            raise ValueError("only one MM client has a supported atom mapping")
        start = next(i for i, line in enumerate(mimic) if line.upper() == "OVERLAPS")
        count = int(mimic[start + 1])
        rows = [list(map(int, row.split())) for row in mimic[start + 2:start + 2 + count]]
        if count != n_qm or len(rows) != count or any(
                len(row) != 4 or row[0] != 2 or row[2] != 1 for row in rows):
            raise ValueError("QM atoms and one-client overlaps disagree")
        if start + 2 + count < len(mimic) and mimic[start + 2 + count][0].isdigit():
            raise ValueError("unaccounted overlap rows")
        targets = [row[3] for row in rows]
        qm = [row[1] for row in sorted(rows, key=lambda row: row[3])]
        if sorted(targets) != list(range(1, count + 1)) or len(set(qm)) != count or any(
                not 1 <= i <= n_mm for i in qm):
            raise ValueError("overlaps are not a one-to-one QM identity")
        result.value = qm
    except (ValueError, TypeError, IndexError) as exc:
        result.skip("QM atom mapping", str(exc), "source cannot establish QM identity")
    return result
