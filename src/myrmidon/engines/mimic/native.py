"""Approved native input inventory and byte-preserving preparation."""

from __future__ import annotations

from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.cpmd_input import (
    parse_cpmd,
)


def native_key(file) -> str:
    """Primary roles are unique; companion plumbing retains each destination separately."""
    return file.role if file.role in {"cpmd_input", "tpr"} else f"native:{file.destination}"


def native_bundle(ctx, stage) -> tuple[dict[str, Path], list[Finding], dict]:
    """Verify approved transport bytes/layout, independently of scientific interpretation."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.engines.mimic.launch import native_path_edit
    from myrmidon.engines.mimic.system import pp_library, qm_pseudopotentials

    files, findings = {}, []
    coverage = {"science": "unverified", "external_dependencies": [],
                "initialization": "supplied native instructions; compatibility unverified"}

    def stop(message):
        findings.append(Precondition(id="NATIVE_BUNDLE_INVALID", message=message,
                                    suggestion="revise and approve the complete native inventory"))

    inventory = stage.native.files
    for role in ("cpmd_input", "tpr"):
        if sum(file.role == role for file in inventory) != 1:
            stop(f"native coupled transport requires exactly one {role}")
    reserved = {"job.sbatch", "cpmd.out", "cpmd.err", *(
        stage.name + suffix for suffix in (".stdout", ".stderr", ".log", ".trr", ".xtc",
                                           ".edr", ".gro", ".cpt"))}
    for file in inventory:
        destination = Path(file.destination)
        if (destination.parts[0] in reserved or destination.parts[0].startswith(".receipt-")
                or any(part.endswith(".myrmidon.json") for part in destination.parts)):
            stop("native destination collides with execution output/provenance: "
                 + file.destination)
        if file.pin is None:
            stop(f"native input has no approved pin: {file.destination}")
            continue
        source = ctx.workspace.resolve(file.pin.path)
        if not source.is_file() or sha256_file(source) != file.pin.sha256:
            stop(f"native pinned input is missing or changed: {file.destination}")
            continue
        files[native_key(file)] = source
    if findings:
        return files, findings, coverage
    content = files["cpmd_input"].read_bytes()
    try:
        native_path_edit(content, ctx.workspace.root)
    except ValueError as exc:
        # No data lost: the complete transport error becomes a blocking finding below.
        stop(str(exc))
    library = pp_library()
    coverage["pseudopotential_library"] = str(library) if library else None
    # Optional dependency coverage, not a renderer or a condition on scientific mode.
    sections = parse_cpmd(content.decode(errors="replace"))
    destinations = {file.destination for file in inventory}
    for name in qm_pseudopotentials(sections):
        if name in destinations and library is not None and (library / name).is_file():
            stop(f"library pseudopotential {library / name} shadows declared local input {name}")
        elif name not in destinations:
            coverage["external_dependencies"].append({"name": name,
                "library": str(library) if library else None, "pinned": False})
    return files, findings, coverage


def prepare_native(ctx, mandate, stage) -> Observation:
    """Record exclusive copies of an approved native inventory without generating input."""
    import tempfile

    from myrmidon.engines.file_origin import copy_native, sidecar_path

    files, findings, coverage = native_bundle(ctx, stage)
    if findings:
        return Observation(ok=False, summary=findings[0].message, findings=findings,
                           error=ToolError(code=findings[0].id, message=findings[0].message))
    directory = Path(tempfile.mkdtemp(prefix="native-", dir=ctx.workspace.stage(stage.name)))
    artifacts, inputs, prepared = [], [], {}
    for file in stage.native.files:
        key = native_key(file)
        source = files[key]
        target = copy_native(source, directory / file.destination, file.pin.sha256)
        prepared[key] = ctx.workspace.relpath(target)
        inputs.append(ArtifactRef.from_path(source, key, root=ctx.workspace.root))
        artifacts.extend([ArtifactRef.from_path(target, key, root=ctx.workspace.root),
                          ArtifactRef.from_path(sidecar_path(target.parent, target.name),
                                                "provenance", root=ctx.workspace.root)])
    return Observation(ok=True, summary=f"Native inventory prepared for {stage.name}; "
                       "scientific interpretation is unverified", files=prepared,
                       artifacts=artifacts, inputs=inputs, coverage=coverage,
                       refs=[f"stage:{stage.name}"])
