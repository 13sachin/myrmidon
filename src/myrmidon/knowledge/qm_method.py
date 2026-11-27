"""The QM part of a Hamiltonian as the stages are computed with it: the base numerics, a
preset over them, the mandate's own choices over both, merged by element; and those
choices in the engine interface's terms."""

from __future__ import annotations

from typing import Any

from myrmidon.core.mandate import QM
from myrmidon.engines.qm import QMChoices, XCAck
from myrmidon.knowledge.methods import Methods, MethodSpec

#: a mandate's QM field -> the method parameter it states
_QM_FIELDS = {"functional": "functional", "pseudopotential_family": "pseudopotentials",
              "pseudopotential_species": "pseudopotential_species",
              "pseudopotential_lmax": "pseudopotential_lmax",
              "pseudopotential_loc": "pseudopotential_loc",
              "pseudopotential_boundaries": "pseudopotential_boundaries",
              "cutoff_ry": "cutoff_ry"}


def take_qm(out: Methods, qm: QM, known: dict[str, MethodSpec]) -> None:
    """The QM part's values in three layers: the base numerics, the preset ``qm.method``
    over them, the mandate's own choices over both; a per-element map merges by element."""
    bases = sorted(m.id for m in known.values() if m.kind == "qm" and m.base)
    if len(bases) > 1:
        out.missing.append(f"several base QM methods ({', '.join(bases)}): keep one")
        return
    layers = [known[bases[0]]] if bases else []
    if qm.method:
        preset = known.get(qm.method)
        if preset is None or preset.kind != "qm" or preset.base:
            out.missing.append(f"no qm method {qm.method!r}; known: " + ", ".join(sorted(
                k for k, m in known.items() if m.kind == "qm" and not m.base)))
            return
        layers.append(preset)
    values: dict[str, tuple[Any, str]] = {}
    for spec in layers:
        values.update({k: (v.value, f"method:{spec.ref}") for k, v in spec.parameters.items()})
    for field, key in _QM_FIELDS.items():
        stated = getattr(qm, field)
        if stated is None or stated == {}:
            continue
        origin = f"mandate:hamiltonian.qm.{field}"
        if isinstance(stated, dict) and isinstance(values.get(key, (None,))[0], dict):
            under, under_origin = values[key]
            values[key] = ({**under, **stated}, f"{origin} ({', '.join(sorted(stated))}) "
                                                f"over {under_origin}")
        else:
            values[key] = (stated, origin)
    if qm.xc_acknowledgements:
        values["xc_acknowledgements"] = ([a.model_dump() for a in qm.xc_acknowledgements],
                                         "mandate:hamiltonian.qm.xc_acknowledgements")
    if layers:
        out.specs["qm"], out.layers["qm"] = layers[-1], layers
    out.values["qm"] = values


def qm_choices(methods: Methods) -> QMChoices | None:
    """The QM part's effective choices as the engine resolves its species from them."""
    if "qm" not in methods.values:
        return None
    values = {k: v for k, (v, _) in methods.values["qm"].items()}
    return QMChoices(
        functional=values.get("functional"), family=values.get("pseudopotentials"),
        species=dict(values.get("pseudopotential_species") or {}),
        lmax=dict(values.get("pseudopotential_lmax") or {}),
        loc=dict(values.get("pseudopotential_loc") or {}),
        boundaries=dict(values.get("pseudopotential_boundaries") or {}),
        cutoff_ry=float(values["cutoff_ry"]) if values.get("cutoff_ry") else None,
        acknowledgements=tuple(XCAck(**a) for a in values.get("xc_acknowledgements") or []))
