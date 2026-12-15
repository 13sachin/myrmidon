"""MDP parsing, and what GROMACS does silently with an mdp as it is on disk.

The checks here are what the engine gets wrong without saying so, each with where it was
learned (``Check``): a MiMiC run's GROMACS half that thermostats, constrains or names no QM
group, new velocities on a continuation, a seed nobody recorded, a dynamics run with no
length. A key the version's catalog does not read as written is said as the catalog sees it.
What grompp itself refuses is grompp's to say; general MD physics (a time step, a thermostat,
a cut-off) is the agent's.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

from myrmidon.core.access import SessionPolicy, require_unsealed
from myrmidon.core.contracts import Property, define_kind
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Check, Finding
from myrmidon.engines.reading import Reading
from myrmidon.knowledge.catalog import Catalog, canonical, catalog_findings, load


def parse_mdp(text: str) -> dict[str, str]:
    """Read mdp values under the catalog's canonical key spellings."""
    catalog = load("gromacs")
    params: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        params[catalog.identity(key)] = value.strip()
    return params


def parse_mdp_file(path: Path) -> dict[str, str]:
    return parse_mdp(path.read_text())


def _normalized(values: dict) -> dict[str, str]:
    """Rendered values and parsed files under one key spelling."""
    return {canonical(k): str(v) for k, v in values.items()}


def _int_of(params: dict[str, str], key: str, default: int) -> Reading[int | None]:
    if key not in params:
        return Reading(default)
    read = _number_of(params[key], section=key)
    if read.value is not None:
        if not read.value.is_integer():
            read.skip(key, params[key], "expected integer")
            return Reading(None, read.unread)
        return Reading(int(read.value), read.unread)
    return Reading(None, read.unread)


def _number_of(value, *, section: str = "numeric value") -> Reading[float | None]:
    read = Reading(None)
    if value is None:
        return read
    try:
        number = float(str(value).strip())
        if not math.isfinite(number):
            raise ValueError("nonfinite number")
        read.value = number
    except (ValueError, IndexError):
        read.skip(section, str(value), "expected finite number")
    return read


def _length(p: dict) -> Reading[tuple[float | None, float | None]]:
    """Run ps and steps, retaining malformed numbers separately from absent values."""
    steps = _int_of(p, "nsteps", -1)
    dt = _number_of(p.get("dt"), section="dt")
    unread = [*steps.unread, *dt.unread]
    if steps.value is None or steps.value < 0:
        return Reading((None, None), unread)
    ps = steps.value * dt.value if dt.value is not None else None
    read = Reading((ps, steps.value), unread)
    if ps is not None and not math.isfinite(ps):
        read.skip("run length", f"{steps.value} * {dt.value}", "nonfinite duration")
        read.value = (None, steps.value)
    return read


def _length_facts(p: dict):
    read = _length(p)
    return read.value, read.findings("MDP values")


def _output(p: dict, keys: tuple[str, ...], default: int = 0):
    readings = [_int_of(p, key, default) for key in keys]
    findings = [f for read in readings for f in read.findings("MDP values")]
    known = any(read.value is not None and read.value > 0 for read in readings)
    value = True if known else None if findings else False
    return value, findings


define_kind(
    "mdp", parse_mdp_file,
    Property("frames", lambda p: _output(p, ("nstxout", "nstxout_compressed", "nstxtcout"))),
    Property("energies", lambda p: _output(p, ("nstenergy",), 1000)),
    Property("forces", lambda p: _output(p, ("nstfout",))),
    normalize=_normalized,
    lookup=lambda p, key: p.get(canonical(key)),
    length=_length_facts,
)


def _same(a: str, b: str) -> bool:
    try:
        return [float(x) for x in a.split()] == [float(x) for x in b.split()]
    except ValueError:
        # No data lost: Text comparison retains non-numeric values.
        return a.strip().lower() == b.strip().lower()


def key_status(params: dict[str, str], catalog: Catalog, installed: str | None = None
               ) -> list[dict]:
    """Each key as the version's catalog sees it — obsolete, renamed, unknown (grompp of the
    ``installed`` version, the catalog's own, reads no such key), unverified (a catalog of
    another version, or none known, lacks it: grompp validates it), decided by nothing the
    harness reasons about (out_of_scope), or known — what ``catalog_findings`` reads."""
    from myrmidon.knowledge.methods import decided_keys

    decided = decided_keys("gromacs")
    out = []
    for key, value in params.items():
        entry = catalog.get(key)
        renamed_to = catalog.renamed_to(key)
        status = ("obsolete" if catalog.is_obsolete(key)
                  else "renamed" if renamed_to
                  else catalog.reads(key, installed=installed) if entry is None
                  else "out_of_scope" if catalog.identity(entry.name) not in decided
                  and not (entry.default is not None and _same(value, entry.default))
                  else "known")
        out.append({"key": key, "label": key, "name": key, "value": value, "status": status,
                    "renamed_to": renamed_to, "version": catalog.version,
                    "default": (entry.default if entry is not None
                                and entry.default not in (None, "") else "unset")})
    return out


_MDP_OPTIONS = "https://manual.gromacs.org/2021.6/user-guide/mdp-options.html"
_MIMIC_MANUAL = "https://manual.gromacs.org/2021.6/reference-manual/special/mimic-qmmm.html"
#: a key's status in the version's catalog, as the finding it raises
KEY_CHECKS = {
    "obsolete": Check(id="MDP_KEY_OBSOLETE", sources=(_MDP_OPTIONS,)),
    "renamed": Check(id="MDP_KEY_RENAMED", sources=(_MDP_OPTIONS,)),
    "out_of_scope": Check(id="MDP_KEY_OUT_OF_SCOPE", sources=(_MDP_OPTIONS,)),
    "unknown": Check(id="MDP_KEY_UNKNOWN", sources=(_MDP_OPTIONS,)),
    "unverified": Check(id="MDP_KEY_UNVERIFIED", sources=(_MDP_OPTIONS,)),
}
MIMIC_NO_QMMM_GRPS = Check(id="MDP_MIMIC_NO_QMMM_GRPS", sources=(_MIMIC_MANUAL,))
# a thermostat or constraints on the GROMACS half of a coupled run is physics the engine gets
# wrong without a word: the render, an override and a researcher's own mdp all stop on it
MIMIC_THERMOSTAT = Check(id="MDP_MIMIC_THERMOSTAT", sources=(_MIMIC_MANUAL,), stops=True)
MIMIC_CONSTRAINTS = Check(id="MDP_MIMIC_CONSTRAINTS", sources=(_MIMIC_MANUAL,), stops=True)
# what mdrun's MiMiC loop refuses with gmx_fatal before the first step: each a stop, cited
MIMIC_UNSUPPORTED = Check(id="MDP_MIMIC_UNSUPPORTED", sources=(
    "https://gitlab.com/gromacs/gromacs/-/blob/v2021.6/src/gromacs/mdrun/mimic.cpp#L174-206",),
    stops=True)
#: (mdp key, the values that turn the feature on, the feature as mimic.cpp names it)
_MIMIC_REFUSES = (
    ("free_energy", ("expanded",), "Expanded ensemble"),
    ("simulated_tempering", ("yes",), "Simulated tempering"),
    ("awh", ("yes",), "AWH"),
    ("imd_group", None, "Interactive MD"),
    ("annealing", None, "Simulated annealing"),
)
RANDOM_SEED = Check(id="MDP_RANDOM_SEED", sources=(f"{_MDP_OPTIONS}#mdp-gen-seed",))
GEN_VEL_ON_CONTINUATION = Check(id="MDP_GEN_VEL_ON_CONTINUATION",
                                sources=(f"{_MDP_OPTIONS}#mdp-continuation",))
NSTEPS_UNSET = Check(id="MDP_NSTEPS_UNSET", sources=(f"{_MDP_OPTIONS}#mdp-nsteps",))
#: GROMACS 2021.6 reads an MRC map's MAPC, MAPR and MAPS words and ignores them: it lays the
#: file's columns, rows and sections along x, y and z whatever axes the header names
_MRC_READER = "https://gitlab.com/gromacs/gromacs/-/blob/v2021.6/src/gromacs/fileio/"
DENSITY_MAP_AXES = Check(id="DENSITY_MAP_AXES", stops=True, sources=(
    f"{_MRC_READER}mrcserializer.cpp#L236",
    f"{_MRC_READER}mrcdensitymapheader.cpp#L100-L116",
    f"{_MDP_OPTIONS}#mdp-density-guided-simulation-reference-density-filename"))
CHECKS = (*KEY_CHECKS.values(), DENSITY_MAP_AXES, MIMIC_NO_QMMM_GRPS, MIMIC_THERMOSTAT,
          MIMIC_CONSTRAINTS, MIMIC_UNSUPPORTED, RANDOM_SEED, GEN_VEL_ON_CONTINUATION,
          NSTEPS_UNSET)
#: integrators that minimise: their nsteps bounds the search, and unset it is GROMACS's own
_MINIMISERS = ("steep", "cg", "l-bfgs")


def _says(params: dict[str, str], key: str, *words: str) -> bool:
    """Whether the mdp sets ``key`` to one of ``words`` (case aside); unset is none."""
    return str(params.get(key, "")).strip().lower() in words


def drawn_velocities(params: dict[str, str]) -> dict:
    """Whether the mdp draws fresh velocities (``gen_vel``) and the seed it draws them from
    (``gen_seed``, None where unset or not an integer)."""
    seed = str(params.get("gen_seed", "")).strip()
    return {"generated": _says(params, "gen_vel", "yes", "true", "on"),
            "seed": int(seed) if seed.lstrip("-").isdigit() else None}


def density_guided(params: dict[str, str]) -> bool:
    """Whether the mdp turns the density-guided forces on."""
    return _says(params, "density_guided_simulation_active", "yes", "true", "on")


def density_map_findings(ctx: ToolContext, params: dict[str, str], run_dir: Path) -> list[Finding]:
    """What refuses the reference map a density-guided run reads (its name taken from the
    run's directory, ``reference.mrc`` unset as GROMACS takes it): a header whose MAPC, MAPR
    and MAPS are not 1, 2, 3, which GROMACS reads as if they were, fitting the atoms into a
    transposed map. Read as GROMACS reads them, three words of the header at a fixed place
    in the byte order its machine stamp states; a map not there is mdrun's to refuse."""
    if not density_guided(params):
        return []
    name = (params.get("density_guided_simulation_reference_density_filename", "").strip()
            or "reference.mrc")
    path = run_dir / name
    if not path.is_file():
        return []
    require_unsealed(SessionPolicy.of(ctx), path.resolve())
    with path.open("rb") as stream:
        header = stream.read(224)
    if len(header) < 224:
        return []
    order = struct.unpack_from(">3i" if header[212] == 0x11 else "<3i", header, 64)
    if order == (1, 2, 3):
        return []
    return [DENSITY_MAP_AXES.finding(
        f"{name} states its columns, rows and sections along axes {order}",
        means="GROMACS lays them along x, y and z regardless: the atoms are fitted into a "
        "transposed map",
        suggestion="write the map with its axes in x, y, z order (MAPC, MAPR, MAPS = 1, 2, 3), "
        "its voxels transposed accordingly, and supply it again")]


def mdp_findings(params: dict[str, str]) -> list[Finding]:
    """What GROMACS does silently with this mdp as it is."""
    out: list[Finding] = []
    yes = ("yes", "true", "on")
    if _says(params, "integrator", "mimic"):
        if not params.get("qmmm_grps", "").strip():
            out.append(MIMIC_NO_QMMM_GRPS.finding(
                "integrator = mimic with no QMMM-grps",
                suggestion="QMMM-grps = the QM index group qm_region writes"))
        if params.get("tcoupl", "").strip() and not _says(params, "tcoupl", "no"):
            out.append(MIMIC_THERMOSTAT.finding(
                f"tcoupl = {params['tcoupl']} in a MiMiC run",
                means="CPMD integrates and thermostats the whole system; a GROMACS thermostat "
                "double-counts", suggestion="tcoupl = no, and the temperature in &CPMD"))
        for key, on, feature in _MIMIC_REFUSES:
            value = str(params.get(key, "")).strip()
            words = value.lower().split()
            if words and (any(w in on for w in words) if on
                          else any(w != "no" for w in words)):
                out.append(MIMIC_UNSUPPORTED.finding(
                    f"{key} = {value} in a MiMiC run",
                    means=f"mdrun's MiMiC loop stops with '{feature} not supported by MiMiC' "
                    "before the first step", suggestion=f"leave {key} unset in a coupled stage"))
        if params.get("constraints", "").strip() and not _says(params, "constraints", "none"):
            out.append(MIMIC_CONSTRAINTS.finding(
                f"constraints = {params['constraints']} in a MiMiC run",
                suggestion="constraints = none"))
    if not params.get("nsteps", "").strip() and not _says(params, "integrator", *_MINIMISERS):
        out.append(NSTEPS_UNSET.finding(
            "nsteps is not set", means="GROMACS defaults nsteps to 0: the run integrates "
            "nothing, and ends as one that finished", assumption="nsteps = 0",
            suggestion="the stage's steps or duration_ps in the mandate"))
    if _says(params, "gen_vel", *yes):
        if not params.get("gen_seed", "").strip() or _says(params, "gen_seed", "-1"):
            out.append(RANDOM_SEED.finding(
                f"gen_vel = yes with gen_seed = {params.get('gen_seed') or 'unset'}",
                assumption="gen_seed = -1 (random): the starting velocities are not on record",
                suggestion="gen_seed = an integer"))
        if _says(params, "continuation", *yes):
            out.append(GEN_VEL_ON_CONTINUATION.finding(
                "gen_vel = yes with continuation = yes",
                suggestion="gen_vel = no on a continuation"))
    return out


def validate_mdp(params: dict[str, str], catalog: Catalog | None = None,
                 installed: str | None = None) -> tuple[list[Finding], list[str]]:
    """What GROMACS does silently with an mdp, and its keys as the version's catalog (the
    newest shipped when none is given) reads them; and the checks that ran."""
    catalog = catalog or load("gromacs")
    keys = catalog_findings(
        key_status(params, catalog, installed), catalog, KEY_CHECKS, noun="key",
        unknown_means="grompp stops on an unknown key, unless max_warn hides the warning and "
        "the value is silently dropped")
    return [*mdp_findings(params), *keys], ["engine_checks", "key_catalog"]


def format_mdp_value(value: object) -> str:
    """GROMACS spelling for a YAML scalar. Booleans become yes/no, which is what
    an input set author writing ``gen_vel: true`` means."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def render_mdp(
    values: dict[str, object],
    origin: dict[str, str] | None = None,
    header: list[str] | None = None,
) -> str:
    """Render an mdp file, naming the source of every value in a trailing comment.

    The comments are for the reader; the machine-readable origin map lives in the
    ``.myrmidon.json`` sidecar next to the file. Both exist because the question
    "where did this number come from" is asked by people and by tools.
    """
    lines = [f"; {line}" for line in (header or [])]
    if lines:
        lines.append("")
    width = max((len(k) for k in values), default=0)
    for key, value in values.items():
        rendered = f"{key.ljust(width)} = {format_mdp_value(value)}"
        source = (origin or {}).get(key)
        lines.append(f"{rendered}  ; {source}" if source else rendered)
    return "\n".join(lines) + "\n"
