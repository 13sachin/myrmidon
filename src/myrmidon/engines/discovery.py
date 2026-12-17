"""Engine discovery: find simulation binaries on this machine, never bundle them.

Missing engines are not errors — their tools are simply not exposed, and the
``doctor`` tool explains what is unavailable and why.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.config import MyrmidonConfig
from myrmidon.core.validation import Finding
from myrmidon.engines import process


def _which(binary: str) -> str | None:
    """shutil.which, resolved to an absolute path — tools run from other cwds."""
    found = shutil.which(binary)
    return str(Path(found).resolve()) if found else None


def _not_runnable_hint(config: MyrmidonConfig, path: str, out) -> str:
    """A binary on PATH that exits non-zero on --version is not available, and saying so
    is the point: reporting it as available makes every later engine call fail with the
    same message deep inside a study instead of here."""
    detail = (out.stderr or out.stdout or "").strip().splitlines()
    why = detail[-1][:200] if detail else f"exit {out.returncode}"
    tail = ""
    if "shared libraries" in why or "cannot open shared object" in why:
        tail = (" — a module-provided library is missing: the environment was not fully "
                "set up")
        if config.env_script:
            tail += f" (env_script {config.env_script} sourced without the module system?)"
        else:
            tail += " (name the module script as env_script in the myrmidon config)"
    return f"found at {path} but not runnable: {why}{tail}"


class EngineInfo(BaseModel):
    name: str
    path: str | None = None
    version: str = "unknown"
    available: bool = False
    hint: str = ""  # why unavailable / how to fix, or an environment trap warning
    data_dir: str | None = None  # gromacs: <prefix>/share/gromacs/top (force fields)
    mpi_library: str | None = None  # gromacs: MPI | thread_mpi | none
    warnings: list[Finding] = Field(default_factory=list)
    #: the subcommands it offers, for a program that is many (mimicpy)
    subcommands: list[str] = []


def _slurm_mpi_trap_warning(config: MyrmidonConfig, path: str,
                            mpi_library: str | None) -> tuple[str, list[Finding]]:
    """Warn when Slurm multi-core execution points at a non-MPI GROMACS binary."""
    if config.backend != "slurm" or mpi_library is None:
        return "", []
    if mpi_library.lower() not in ("thread_mpi", "none"):
        return "", []
    _, node = config.compute.billing()
    cores_per_node = max(
        node.cores_per_node,
        config.compute.cores_per_node,
        *(p.cores_per_node for p in config.compute.partitions.values()),
    )
    if cores_per_node <= 1:
        return "", []
    msg = (
        f"'{config.gromacs_bin}' ({path}) is built with MPI library '{mpi_library}': "
        "launching a thread_mpi or non-MPI GROMACS binary under multi-task srun on Slurm "
        "spawns independent colliding single-node simulations on every rank instead of one "
        'parallel job — set gromacs_bin = "gmx_mpi" in the myrmidon config'
    )
    finding = Finding(
        id="GROMACS_SLURM_THREAD_MPI",
        severity="warn",
        message=msg,
        suggestion='set gromacs_bin = "gmx_mpi" in the myrmidon config',
        details={
            "gromacs_bin": config.gromacs_bin,
            "executable": path,
            "mpi_library": mpi_library,
            "backend": config.backend,
            "cores_per_node": cores_per_node,
        },
    )
    return msg, [finding]


def find_gromacs(config: MyrmidonConfig) -> EngineInfo:
    path = _which(config.gromacs_bin)
    if path is None:
        return EngineInfo(
            name="gromacs",
            hint=f"'{config.gromacs_bin}' not on PATH — set gromacs_bin in the "
            "myrmidon config or load the GROMACS module",
        )
    try:
        out = process.run(None, "gromacs", [path, "--version"], timeout=30)
    except (OSError, process.TimeoutExpired) as exc:
        # No data lost: Failure is retained in EngineInfo.hint.
        return EngineInfo(name="gromacs", path=path, hint=f"found but not runnable: {exc}")
    if out.returncode != 0:
        # on PATH but unable to run: typically a module-provided shared library missing
        # because the environment was not fully set up (exit 127 + a loader message)
        return EngineInfo(name="gromacs", path=path,
                          hint=_not_runnable_hint(config, path, out))
    text = out.stdout + out.stderr
    m = re.search(r"GROMACS version:?\s*(\S+)", text)
    version = m.group(1) if m else "unknown"
    mm = re.search(r"MPI library:\s*(\S+)", text, re.I)
    mpi_library = mm.group(1) if mm else None
    data_dir = None
    pm = re.search(r"Data prefix:\s*(\S+)", text)
    if pm:
        candidate = Path(pm.group(1)) / "share" / "gromacs" / "top"
        if candidate.is_dir():
            data_dir = str(candidate)
    hint, warnings = _slurm_mpi_trap_warning(config, path, mpi_library)
    return EngineInfo(
        name="gromacs", path=path, version=version, available=True,
        data_dir=data_dir, mpi_library=mpi_library, hint=hint, warnings=warnings,
    )


def find_cpmd(config: MyrmidonConfig) -> EngineInfo:
    path = _which(config.cpmd_bin)
    if path is None:
        return EngineInfo(
            name="cpmd",
            hint=f"'{config.cpmd_bin}' not on PATH — set cpmd_bin in the myrmidon config",
        )
    # CPMD prints its version only on a real run; record presence, verify later.
    return EngineInfo(name="cpmd", path=path, version="unknown", available=True)


#: a subcommand as mimicpy's help lists it: four spaces, its name, then its help or nothing
_SUBCOMMAND = re.compile(r"^ {4}([a-z][a-z0-9-]*)(?: {2,}|$)", re.M)


def find_mimicpy(config: MyrmidonConfig) -> EngineInfo:
    path = _which(config.mimicpy_bin)
    if path is None:
        return EngineInfo(
            name="mimicpy",
            hint=f"'{config.mimicpy_bin}' not on PATH — pip install mimicpy, or set "
            "mimicpy_bin in the myrmidon config",
        )
    try:  # its subcommands are its own modules (mimicpy/cli/), listed by its help
        out = process.run(None, "mimicpy", [path, "-h"], timeout=120)
    except (OSError, process.TimeoutExpired) as exc:
        # No data lost: Failure is retained in EngineInfo.hint.
        return EngineInfo(name="mimicpy", path=path, hint=f"found but not runnable: {exc}")
    if out.returncode != 0:
        return EngineInfo(name="mimicpy", path=path, hint=_not_runnable_hint(config, path, out))
    listed = out.stdout.partition("valid subcommands:")[2]
    version = re.search(r"Running version (\S+)", out.stdout)
    return EngineInfo(name="mimicpy", path=path, available=True,
                      version=version.group(1) if version else "unknown",
                      subcommands=_SUBCOMMAND.findall(listed))


def find_chimerax(config: MyrmidonConfig) -> EngineInfo:
    path = _which(config.chimerax_bin)
    if path is None:
        # macOS app bundle (not on PATH by default); newest version wins.
        candidates = sorted(
            Path("/Applications").glob("ChimeraX*.app/Contents/bin/ChimeraX"),
            reverse=True,
        )
        path = str(candidates[0]) if candidates else None
    if path is None:
        return EngineInfo(
            name="chimerax",
            hint=f"'{config.chimerax_bin}' not on PATH and no ChimeraX*.app in "
            "/Applications — install from https://www.rbvi.ucsf.edu/chimerax/ or set "
            "chimerax_bin in the myrmidon config",
        )
    try:
        out = process.run(None, "chimerax", [path, "--version"], timeout=120)
    except (OSError, process.TimeoutExpired) as exc:
        # No data lost: Failure is retained in EngineInfo.hint.
        return EngineInfo(name="chimerax", path=path, hint=f"found but not runnable: {exc}")
    if out.returncode != 0:
        return EngineInfo(name="chimerax", path=path,
                          hint=_not_runnable_hint(config, path, out))
    m = re.search(r"ChimeraX version:?\s*(\S+)", out.stdout + out.stderr)
    return EngineInfo(
        name="chimerax",
        path=path,
        version=m.group(1) if m else "unknown",
        available=True,
    )


def find_povray(config: MyrmidonConfig) -> EngineInfo:
    path = _which(config.povray_bin)
    if path is None:
        return EngineInfo(name="povray", hint=f"'{config.povray_bin}' not on PATH — set "
                          "povray_bin in the myrmidon config")
    return EngineInfo(name="povray", path=path, available=True)


def find_vmd(config: MyrmidonConfig, povray: EngineInfo) -> EngineInfo:
    """VMD able to draw without a display: it starts in text mode and lists a renderer this
    machine can finish — POV-Ray scene files with ``povray`` found, or its built-in Tachyon."""
    path = _which(config.vmd_bin)
    if path is None:
        return EngineInfo(name="vmd", hint=f"'{config.vmd_bin}' not on PATH — set vmd_bin in "
                          "the myrmidon config or load the VMD module")
    try:
        out = process.run(None, "vmd", [path, "-dispdev", "text", "-eofexit"],
                          stdin="puts \"renderers: [render list]\"\n", timeout=120)
    except (OSError, process.TimeoutExpired) as exc:
        # No data lost: Failure is retained in EngineInfo.hint.
        return EngineInfo(name="vmd", path=path, hint=f"found but not runnable: {exc}")
    listed = re.search(r"^renderers: (.*)$", out.stdout, re.M)
    if out.returncode != 0 or listed is None:
        return EngineInfo(name="vmd", path=path, hint=_not_runnable_hint(config, path, out))
    version = re.search(r"VMD for \S+, version (\S+)", out.stdout)
    renderers = listed.group(1).split()
    if not ("TachyonInternal" in renderers or (povray.available and "POV3" in renderers)):
        return EngineInfo(name="vmd", path=path, hint="found, but it has no built-in Tachyon "
                          f"and {povray.hint or 'writes no POV-Ray scene'}")
    return EngineInfo(name="vmd", path=path, available=True,
                      version=version.group(1) if version else "unknown")


#: what the ligand tool runs beside acpype: Open Babel, which converts the bonded file it reads
ACPYPE_NEEDS = ("obabel",)


def find_acpype(config: MyrmidonConfig) -> EngineInfo:
    """acpype on PATH, or beside the harness's own interpreter (the conda environment it
    was installed into), with Open Babel beside it or on PATH. AmberTools is acpype's to
    find: a missing antechamber or sqm is in its log."""
    path = _which(config.acpype_bin)
    if path is None:
        beside = Path(sys.executable).parent / config.acpype_bin
        path = str(beside) if beside.is_file() else None
    if path is None:
        return EngineInfo(
            name="acpype",
            hint=f"'{config.acpype_bin}' not on PATH — conda install -c conda-forge "
            "ambertools acpype into the harness's environment, or set acpype_bin",
        )
    here = Path(path).parent
    lacking = [b for b in ACPYPE_NEEDS if not (here / b).is_file() and _which(b) is None]
    if lacking:
        return EngineInfo(name="acpype", path=path,
                          hint=f"found, but not {', '.join(lacking)}, which it runs — "
                          "install openbabel beside it")
    try:
        out = process.run(None, "acpype", [path, "-v"], timeout=60)
    except (OSError, process.TimeoutExpired) as exc:
        # No data lost: Failure is retained in EngineInfo.hint.
        return EngineInfo(name="acpype", path=path, hint=f"found but not runnable: {exc}")
    if out.returncode != 0:
        return EngineInfo(name="acpype", path=path, hint=_not_runnable_hint(config, path, out))
    m = re.search(r"\bv\.\s*(\S+)", out.stdout + out.stderr)
    return EngineInfo(name="acpype", path=path, version=m.group(1) if m else "unknown",
                      available=True)


def discover(config: MyrmidonConfig) -> dict[str, EngineInfo]:
    povray = find_povray(config)
    found = {
        "gromacs": find_gromacs(config),
        "cpmd": find_cpmd(config),
        "mimicpy": find_mimicpy(config),
        "chimerax": find_chimerax(config),
        "vmd": find_vmd(config, povray),
        "povray": povray,
        "acpype": find_acpype(config),
    }
    # the capability the viewer tools require: either renderer draws a scene
    drawing = [found[name] for name in ("chimerax", "vmd") if found[name].available]
    found["viz"] = EngineInfo(
        name="viz", available=bool(drawing), version=" + ".join(i.name for i in drawing)
        or "unknown", hint="" if drawing else "no renderer: "
        f"{found['chimerax'].hint}; {found['vmd'].hint}")
    return found
