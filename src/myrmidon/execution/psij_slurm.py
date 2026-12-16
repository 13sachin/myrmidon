"""Myrmidon's PSI/J Slurm executor and allocation translation."""

from __future__ import annotations

import re
import subprocess
from datetime import timedelta
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import IO, TYPE_CHECKING

from myrmidon.errors import MyrmidonError
from myrmidon.execution.backend import SubmissionRejected
from myrmidon.execution.slurm import sbatch_environment

if TYPE_CHECKING:
    from psij import Job, JobExecutor
    from psij import JobSpec as PsijJobSpec

    from myrmidon.config import MyrmidonConfig
    from myrmidon.execution.backend import JobSpec

_EXECUTOR_NAME = "myrmidon-slurm"
_PSIJ_VERSION = "0.9.11"
_TEMPLATE_SHA256 = "edfcb20009955a03f71ced2b4b768c7021455e343abb5ed24589b0de7b6259a4"
_TEMPLATE_ERROR = (
    "Incompatible PSI/J Slurm template. Install myrmidon[psij] with PSI/J 0.9.11."
)


def _check_launcher_path(path: Path | None) -> None:
    # The pinned single launcher expands its own directory and stream paths unquoted.
    if path is not None and re.search(r"[\s*?\[\x00]", str(path)):
        raise SubmissionRejected(
            "PSI/J's single launcher requires work and stream paths without spaces or "
            "shell glob characters. Rename the path or select the native Slurm backend."
        )


def configure_slurm(job_spec: PsijJobSpec, spec: JobSpec, config: MyrmidonConfig) -> None:
    """Set the Slurm allocation and keep the launch wrapper in charge of the ranks."""
    from psij import JobAttributes, ResourceSpecV1

    res = spec.resources
    if min(res.ntasks, res.cpus_per_task, res.walltime_min) < 1 or res.gpus < 0:
        raise SubmissionRejected("Slurm requires positive tasks, CPUs and duration, and GPUs ≥ 0.")
    if res.gpu and (res.gpu.allocation != "gpus" or res.gpu.gpu_type
                    or res.gpu.launcher != "srun" or res.gpu.srun_args):
        raise SubmissionRejected("Use native Slurm for typed GPU requests or custom steps.")
    if config.slurm.extra_sbatch_lines:
        raise SubmissionRejected(
            "PSI/J Slurm cannot apply [slurm] extra_sbatch_lines. Move environment setup "
            "to env_script, or select the native Slurm backend for raw batch lines."
        )

    partition = res.partition or config.slurm.partition or config.compute.default_partition
    if partition and "," in partition:
        raise SubmissionRejected("A Slurm partition list cannot be priced. Choose one partition.")
    account = res.account or config.slurm.account
    for field, value in (("job name", spec.attempt_id), ("partition", partition),
                         ("account", account)):
        if value is not None and not re.fullmatch(r"[a-zA-Z0-9_.@,+-]+", value):
            raise SubmissionRejected(f"Unsupported PSI/J Slurm {field}. Use a Slurm identifier.")
    if job_spec.directory is not None and any(
        char in str(job_spec.directory) for char in "\x00\r\n\"\\"
    ):
        raise SubmissionRejected(
            "PSI/J Slurm cannot quote the working directory in a batch directive. "
            "Rename the directory or select the native Slurm backend."
        )
    for path in (spec.executor_work_dir, job_spec.stdin_path, job_spec.stdout_path,
                 job_spec.stderr_path):
        _check_launcher_path(path)

    for name in job_spec.environment or {}:
        if (not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name)
                or name in {"BASH_ENV", "SLURM_JOB_ID", "PSIJ_NODEFILE"}
                or name.startswith("_PSIJ_")):
            raise SubmissionRejected(f"Unsupported environment variable for PSI/J Slurm: {name!r}.")

    job_spec.name = spec.attempt_id
    job_spec.inherit_environment = False
    job_spec.launcher = "single"
    job_spec.resources = ResourceSpecV1(
        process_count=res.ntasks, cpu_cores_per_process=res.cpus_per_task,
    )
    # Slurm counts these GPUs across the allocation.
    job_spec.attributes = JobAttributes(
        duration=timedelta(minutes=res.walltime_min),
        queue_name=partition,
        account=account,
        custom_attributes={"slurm.gpus": res.gpus, **({"slurm.nodes": 1} if res.gpu else {})}
        if res.gpus else None,
    )


@cache
def _register_executor() -> None:
    from packaging.version import Version
    from psij import Descriptor, JobExecutor

    JobExecutor.register_executor(
        Descriptor(
            name=_EXECUTOR_NAME, version=Version(_PSIJ_VERSION),
            cls=f"{__name__}._MyrmidonSlurmExecutor",
        ),
        root=str(Path(__file__).resolve().parents[2]),
    )


def create_executor(work_dir: Path) -> JobExecutor:
    """Select the registered executor and retain native-ID sidecars across restarts."""
    from psij import JobExecutor, __version__
    from psij.executors.batch.slurm import SlurmExecutorConfig

    if __version__ != _PSIJ_VERSION:
        raise SubmissionRejected(_TEMPLATE_ERROR)
    work_dir = work_dir.absolute()
    _check_launcher_path(work_dir)
    _register_executor()
    return JobExecutor.get_instance(
        _EXECUTOR_NAME, version_constraint=f"=={_PSIJ_VERSION}",
        config=SlurmExecutorConfig(work_directory=work_dir, keep_files=True),
    )


def __getattr__(name: str) -> object:
    # PSI/J loads the descriptor's class from this file. Resolve its optional base
    # class only during registration so this module can also be imported without PSI/J.
    if name != "_MyrmidonSlurmExecutor":
        raise AttributeError(name)

    import pystache
    from psij.executors.batch import slurm

    class _MyrmidonSlurmExecutor(slurm.SlurmJobExecutor):
        def __init__(self, url=None, config=None):
            template_path = Path(slurm.__file__).parent / "slurm" / "slurm.mustache"
            try:
                template = template_path.read_bytes()
            except OSError as exc:
                raise SubmissionRejected(_TEMPLATE_ERROR) from exc
            if sha256(template).hexdigest() != _TEMPLATE_SHA256:
                raise SubmissionRejected(_TEMPLATE_ERROR)
            source = template.decode()
            source = source.replace("job.name", "job.spec.name")
            # ResourceSpecV1 infers one node when only the total task count is set.
            # Leave placement to Slurm, as for a native submission.
            source = re.sub(
                r"    {{#computed_(?:node_count|processes_per_node)}}\n"
                r"#SBATCH [^\n]+\n    {{/computed_(?:node_count|processes_per_node)}}\n",
                "", source,
            )
            # Directives are parsed by Slurm. Shell paths in the body use PSI/J's
            # shell escaping, with native ID expansion kept outside the quoted path.
            source = source.replace('--chdir="{{.}}"', '--chdir="{{{.}}}"')
            source = source.replace('"{{psij.script_dir}}/$SLURM_JOB_ID', (
                '{{psij.script_dir}}/"${SLURM_JOB_ID:?Slurm allocation ID required}'
            ))
            # Start with Slurm's minimal environment, then let srun steps inherit
            # the explicit overrides and the environment prepared by the wrapper.
            source = source.replace("#SBATCH --export=NONE", "#SBATCH --export=NIL")
            source = source.replace("{{/env}}", "{{/env}}\nexport SLURM_EXPORT_ENV=ALL")
            source = source.replace(
                'echo "$?" > ',
                '_PSIJ_EXIT_CODE=$?\nprintf "%s\\n" "$_PSIJ_EXIT_CODE" > ',
            )
            self._submit_template = pystache.parse(
                source.rstrip() + ' || exit 1\nexit "$_PSIJ_EXIT_CODE"\n'
            )
            super().__init__(url=url, config=config)

        def _run_command(self, cmd: list[str]) -> str:
            if cmd[0] != "sbatch":
                return super()._run_command(cmd)
            result = subprocess.run(cmd, env=sbatch_environment(), capture_output=True, text=True)
            if result.returncode:
                # PSI/J uses the exception's output to distinguish a refusal from a lost reply.
                raise subprocess.CalledProcessError(result.returncode, cmd,
                                                     output=result.stdout + result.stderr)
            return result.stdout

        def job_id_from_submit_output(self, out: str) -> str:
            """Require an unambiguous sbatch acknowledgment before binding an allocation."""
            match = re.fullmatch(r"Submitted batch job ([1-9][0-9]*)", out.strip())
            if match is None:
                raise MyrmidonError(
                    "Slurm returned an ambiguous submission response. "
                    "Reconcile the job by its attempt identifier."
                )
            return match[1]

        def generate_submit_script(
            self, job: Job, context: dict[str, object], submit_file: IO[str],
        ) -> None:
            """Write the native-ID exit sidecar and propagate the launcher's status."""
            submit_file.write(self.generator.renderer.render(self._submit_template, context))

    return _MyrmidonSlurmExecutor
