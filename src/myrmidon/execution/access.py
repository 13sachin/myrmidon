"""What a confined process of the session reaches, from the session's policy
(core/access.py): the same roots are what the kernel holds a confined process to
(``allowlist``, execution/sandbox.py), so the server's rule and the kernel's cannot disagree.
"""

from __future__ import annotations

import os
from pathlib import Path

from myrmidon.core.access import SessionPolicy, _inside, sealed_files
from myrmidon.core.tool import Refused
from myrmidon.core.validation import Explanation, Precondition
from myrmidon.execution.sandbox import Allowlist


def allowlist(policy: SessionPolicy) -> Allowlist:
    """The kernel's view of this policy: what a confined process of the session may read
    and write. Read is the study, the project directory, the project's other studies and
    the listed roots; write is ``roots("write_workspace")``. A hidden path under a read
    root is the server's refusal alone: the kernel grants a directory whole."""
    own = [policy.study, *([policy.home] if policy.home and policy.home != policy.study else [])]
    read = (*own, *([policy.project] if policy.project else []), *policy.siblings(), *policy.read)
    return Allowlist(read=read, write=tuple(policy.roots("write_workspace")),
                     sealed=(*policy.logins, *(p for root in read for p in sealed_files(root))))


def protected(*more: Path) -> tuple[Path, ...]:
    """What no confined process reads: the person's configuration directory (the secrets
    file's home), the harness's own package (its bridge and a client's extension excepted,
    each granted as one file), and ``more`` (a secrets file kept elsewhere)."""
    import myrmidon
    from myrmidon.config import MyrmidonConfig

    config_dir = MyrmidonConfig.candidates()[-1].parent
    return tuple(p.expanduser().resolve() for p in (config_dir, Path(myrmidon.__file__).parent,
                                                     *more))


def sdk_root() -> Path:
    """The directory a confined script imports ``myrmidon_study`` from, which holds that
    package alone: ``myrmidon_sdk`` beside the installed harness, ``sdk`` in its repository.
    Neither holds the harness, so granting it exposes nothing protected."""
    import myrmidon

    package = Path(myrmidon.__file__).resolve().parent
    for root in (package.parent / "myrmidon_sdk", package.parent.parent / "sdk"):
        if (root / "myrmidon_study" / "__init__.py").is_file():
            return root
    raise FileNotFoundError(f"no myrmidon_study beside the harness at {package}")


def exposes(root: Path, kept: tuple[Path, ...] | None = None) -> Path | None:
    """The protected path a grant of ``root`` would open (the root holds it), else None."""
    root = root.expanduser().resolve()
    return next((p for p in (kept if kept is not None else protected())
                 if p.is_relative_to(root)), None)


def python_reads(executable: Path, site: bool = False) -> tuple[Path, ...]:
    """What an interpreter reads: itself, its shared libraries and its standard library;
    with ``site``, the packages installed beside it too, the harness's own excepted (the
    study SDK, ``myrmidon_study`` and ``myrmidon_sdk``, is not the harness)."""
    import sysconfig

    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    out = [executable.resolve(), *(p for p in stdlib.parent.iterdir() if p != stdlib),
           *(p for p in stdlib.iterdir() if p.name != "site-packages")]
    packages = stdlib / "site-packages"
    if site and packages.is_dir():
        out += [p for p in packages.iterdir() if p.name.lower().startswith(
            ("myrmidon_study", "myrmidon_sdk")) or not p.name.lower().startswith(
            ("myrmidon", "__editable__.myrmidon", "_myrmidon"))]
    return tuple(out)


def script_writes(policy: SessionPolicy, paths: list[Path], stage: Path, *,
                  problems: list | None = None) -> tuple[Path, ...]:
    """The directories a model-written script may write, as named (its working directory,
    the directories of its outputs and results, its temporary directory): each inside the
    directory this call makes (``stage``, a fresh run directory), or a ``write_workspace``
    root (the study's ``workspace/``, the listed roots). A stage's managed inputs and
    outputs, the study's records and anything outside are a refusal naming the path, before
    anything is made."""
    stage = stage.expanduser().resolve()
    out = []
    for path in paths:
        target = path.expanduser().resolve()
        if not (target.is_relative_to(stage) or _inside(policy, target, "write_workspace")):
            shown = policy.display(path)
            roots = [name for root in (stage, *policy.roots("write_workspace"))
                     if (name := policy.display(root)) is not None]
            reason = Precondition(
                id="ACCESS_OUTSIDE_SESSION",
                message=f"{shown or 'the path'} is outside the script's writable directories "
                f"({', '.join(roots)})",
                suggestion="leave cwd unset (the call's stage) or name workspace/, and declare "
                "outputs there; the researcher lists other directories under [sandbox] write",
                needs=["cwd", "outputs"])
            finding = Explanation.of(
                reason, "This directory cannot be granted to the script.",
                received=shown, expected=roots)
            if problems is None:
                raise Refused([finding])
            problems.append(finding)
            continue
        out.append(target)
    return tuple(dict.fromkeys(out))


def engine_reads(engines: dict) -> tuple[Path, ...]:
    """Each discovered engine's install (the prefix its binary is in) and data directory
    (a force field's files), as the session's processes read them."""
    return tuple(dict.fromkeys(
        Path(p) for info in engines.values() if getattr(info, "available", True)
        for p in (Path(info.path).resolve().parent.parent if info.path else None,
                  info.data_dir) if p))


def software_reads(engines: dict | None = None, *, exclude: tuple[Path, ...] = ()
                   ) -> tuple[Path, ...]:
    """The software a confined program runs on, beyond the system: the harness's interpreter
    with its installed packages (the harness's own excepted), the directories of this
    process's PATH and library path, and each engine's install and data directory; a
    directory that would expose a protected path or a separately granted executable
    in ``exclude`` is left out."""
    import sys

    found = [*python_reads(Path(sys.executable), site=True),
             *(Path(d) for key in ("PATH", "LD_LIBRARY_PATH")
               for d in os.environ.get(key, "").split(os.pathsep) if d),
             *engine_reads(engines or {})]
    kept = protected(*exclude)
    return tuple(p for p in dict.fromkeys(found) if exposes(p, kept) is None)
