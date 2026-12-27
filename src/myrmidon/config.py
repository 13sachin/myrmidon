"""Per-machine configuration.

The repository holds code; each machine holds a config. Machine-specific facts
(engine binary names/paths, default execution backend, SLURM defaults) live in a
TOML file that is never committed:

    1. $MYRMIDON_CONFIG (explicit path), else
    2. ./.myrmidon.toml (project-local override), else
    3. ~/.config/myrmidon/config.toml, else
    4. built-in defaults.

Individual keys can also be overridden via MYRMIDON_* environment variables
(e.g. MYRMIDON_GROMACS_BIN=gmx_mpi).

``MyrmidonConfig.from_file`` (``--config FILE`` on ``serve`` and ``run``) skips all of
that: the file is the whole configuration, and nothing about the machine, the working
directory or the shell changes what a session runs with.
"""

from __future__ import annotations

import json
import os
import tomllib
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator

from myrmidon import registered
from myrmidon.errors import ConfigError

#: the entry-point group an execution backend is registered under, each
#: ``<name> = "<module>:<attribute>"`` naming an ``execution/backend.py::BackendKind``
BACKENDS = "myrmidon.backends"
#: the backends that ship with the harness, each registered as an entry point of the group
#: states it
BUILT_IN_BACKENDS = {
    "local": "myrmidon.execution.local:LOCAL",
    "slurm": "myrmidon.execution.slurm:SLURM",
    "psij-local": "myrmidon.execution.psij_backend:PSIJ_LOCAL",
    "psij-slurm": "myrmidon.execution.psij_backend:PSIJ_SLURM",
}


SECRETS_NAME = "secrets.env"


def codex_login() -> Path:
    """The file used by a file-backed Codex login."""
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser() / "auth.json"


def login_files() -> tuple[Path, ...]:
    """Login files withheld from the session, before any client state is redirected."""
    config = MyrmidonConfig.candidates()[-1].expanduser()
    claude = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude").expanduser()
    return config.parent / SECRETS_NAME, codex_login(), claude / ".credentials.json"


def backend_choices() -> tuple[str, ...]:
    """The names a configuration may state as its backend: those that ship with the harness
    in the table's order, then each an installed distribution registers, in name order."""
    return tuple(registered(BACKENDS, BUILT_IN_BACKENDS))


def backend_kind(name: str):
    """What is registered under a backend's name: an ``execution/backend.py::BackendKind``,
    loaded by name since this module is below it in the import order; None for a name
    nothing registers."""
    entry = registered(BACKENDS, BUILT_IN_BACKENDS).get(name)
    return entry.load() if entry is not None else None


def backend_family(name: str) -> str:
    """The resource family a registered backend states; any other name is its own."""
    kind = backend_kind(name)
    return kind.family if kind is not None else name


def validate_backend(name: str, *, require_extra: bool = False) -> str:
    """Check a configured adapter and, before use, its optional dependency."""
    entry = registered(BACKENDS, BUILT_IN_BACKENDS).get(name)
    if entry is None:
        choices = ", ".join(backend_choices())
        raise ConfigError(f"Unknown execution backend {name!r}. Set backend to one of {choices}.")
    if require_extra and (kind := entry.load()).extra and find_spec(kind.extra) is None:
        raise ConfigError(f"Backend {name!r} requires the optional dependency {kind.extra!r}. "
                          f"Install it with `python -m pip install 'myrmidon[{kind.extra}]'` "
                          "or, from a checkout, "
                          f"`python -m pip install -e '.[{kind.extra}]'`")
    return name


@cache
def executable_defaults() -> dict[str, dict]:
    """Executable defaults and discovery candidates supplied with the engines."""
    return json.loads((Path(__file__).parent / "engines" / "executables.json").read_text())


class SlurmDefaults(BaseModel):
    partition: str | None = None
    account: str | None = None
    walltime_min: int = 60
    ntasks: int = 1
    extra_sbatch_lines: list[str] = Field(default_factory=list)
    # How coupled (MiMiC) programs share one allocation:
    #   "steps"      — one backgrounded `srun --exact` step per program
    #   "multi-prog" — a single `srun --multi-prog` with a rank-range conf file
    #                  (the launch mode validated with ParaStationMPI)
    coupled_launch: Literal["steps", "multi-prog"] = "steps"
    srun_args: list[str] = Field(default_factory=list)  # e.g. --distribution=block:cyclic
    # A per-user submit limit is a fact about this site, not about a campaign: sbatch
    # refusals matching these patterns are retried after the waits below, so no campaign
    # carries its own regex.
    submit_retry_on: list[str] = Field(
        default_factory=lambda: [r"QOSMax\w*Limit", r"AssocMax\w*Limit", r"submit limit"]
    )
    submit_retry_backoff_s: list[int] = Field(default_factory=lambda: [30, 60, 120, 300])
    # The shortest interval between two scheduler polls of one job by a waiting driver; the
    # job's own log is read between them.
    status_poll_s: float = Field(default=60.0, ge=1)


#: the file a studies root keeps measured paces in where no machine-wide cache is named
PACE_FILE = ".pace.json"


class GPUProfile(BaseModel, extra="forbid"):
    """The allocation, MPI launch and offload policy of a GPU partition."""

    ranks_per_gpu: int = Field(ge=1)
    threads_per_rank: int = Field(ge=1)
    allocation: Literal["gpus", "gres"] = "gpus"
    gpu_type: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.-]+$")
    launcher: str = Field(default="srun", min_length=1)
    srun_args: list[str] = Field(default_factory=list)
    offload: dict[Literal["nb", "pme", "pmefft", "bonded", "update"],
                  Literal["gpu", "cpu", "auto"]] = Field(default_factory=dict)


class PartitionCompute(BaseModel):
    """How one scheduler partition charges, as the scheduler states it.

    Discovery records physical cores and the node rate. A shared GPU partition
    charges by requested physical cores and devices under its configured rule.
    Exclusive partitions charge the inclusive rate for each occupied node.
    """

    cores_per_node: int = Field(ge=1)
    billed_per_node_h: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    cpu_weight: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    gpu_weight: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    billing_rule: Literal["sum", "max"] | None = None
    gpu: GPUProfile | None = None
    gpus_per_node: int = Field(default=0, ge=0, exclude_if=lambda n: not n)
    node_exclusive: bool = True
    note: str = ""  # what the scheduler bills that this price leaves out
    # the longest a job may run here, by the partition's own limit and its QoS; None: no limit
    max_walltime_min: int | None = None

    @model_validator(mode="after")
    def _node_rate(self) -> PartitionCompute:
        if self.billed_per_node_h is None:
            if self.node_exclusive or not self.cpu_weight:
                raise ValueError("state billed_per_node_h or a shared partition's CPU weight")
            self.billed_per_node_h = self.cores_per_node * self.cpu_weight
        return self


class PlausibleStep(BaseModel):
    """What one coupled QM/MM step plausibly takes on this machine, for a QM region of stated
    electrons and cell volume at a stated cutoff on a stated number of cores: the reference a
    first coupled run is booked from, scaled to its own region by the engine's step model (the
    catalog's ``qm_step_cost``), before any step has been measured here. The default is a
    median 3.2 s per step of the 10-atom acetone region (24 electrons, BLYP) at 70 Ry on 5
    cores (tests/fixtures/cpmd/acetone_coupled.ENERGIES); that run's own cell is not recorded,
    so its volume is the tutorial region's prepared cell, 6370.5 bohr³
    (tests/fixtures/cpmd/mimic_nve_test.out)."""

    s_per_step: float = Field(default=3.2, gt=0)
    functional: str = "GGA_XC_BLYP"
    n_electrons: int = Field(default=24, gt=0)
    volume_bohr3: float = Field(default=6370.5, gt=0)
    cutoff_ry: float = Field(default=70.0, gt=0)
    cores: int = Field(default=5, gt=0)


class ComputeDefaults(BaseModel):
    """How this machine charges compute — drives the core-hour gate and summary.

    Example: on a cluster that allocates nodes exclusively (48 cores each), a 1-task
    job on one node costs 48 core-h per hour: ``cores_per_node = 48``,
    ``node_exclusive = true``.
    """

    cores_per_node: int = 1
    node_exclusive: bool = False
    block_core_h: float | None = None  # submissions above this are refused
    # the fastest a single MD job plausibly runs here (ns/day, small system, one
    # node); a booking that needs more than this cannot finish the run it carries
    plausible_ns_per_day: float = 1000.0
    # seconds an AM1-BCC charge calculation of 50 atoms is taken to need until one is
    # measured here; a molecule's is scaled by the cube of its atom count
    plausible_charge_s: float = 60.0
    plausible_s_per_step: PlausibleStep = Field(default_factory=PlausibleStep)
    # the least a dynamics run is booked for before any run here has been measured: its
    # pace above is a ceiling, so a booking from it alone would be too short
    unmeasured_walltime_min: int = 10
    # the fastest an energy minimisation plausibly goes here, in atom-steps per second
    # for one job. Measured, not guessed: GROMACS 2021.6, 22 378 atoms, 10 995
    # steepest-descent steps in 10 minutes on one exclusive 48-core node is 4.1e5
    # atom-steps/s. Used as measured — per job, like
    # plausible_ns_per_day — because the rate per core is not the same number on a
    # different system size. A minimisation whose steps × atoms needs more than the
    # booking can deliver is stopped at the time limit, not finished.
    plausible_em_atom_steps_per_s: float = 410_000.0
    # per partition, read from the scheduler by `myrmidon init`; a partition not listed is
    # priced from the machine-wide numbers above
    partitions: dict[str, PartitionCompute] = Field(default_factory=dict)
    gpu_partition: str | None = None
    default_partition: str | None = None  # the scheduler's own default, read by `init`
    # where a submission that names no partition goes: [slurm] partition, else the default
    _submit_partition: str | None = PrivateAttr(default=None)

    def billing(self, partition: str | None = None, *, gpus: int = 0
                ) -> tuple[str, PartitionCompute]:
        """Resolve the tariff. Only a CPU booking can use the machine-wide fallback."""
        if gpus:
            name = partition or self.gpu_partition
            node = self.partitions.get(name)
            if not node or not node.gpus_per_node or node.note:
                raise ConfigError(f"GPU capacity or price is unknown on partition {name!r}")
            if not node.node_exclusive and None in (
                    node.cpu_weight, node.gpu_weight, node.billing_rule):
                raise ConfigError(f"{name!r} needs CPU and GPU weights and a billing rule")
            return name, node
        name = partition or self._submit_partition or self.default_partition or ""
        if name in self.partitions:
            return name, self.partitions[name]
        return "", PartitionCompute(cores_per_node=self.cores_per_node,
                                    billed_per_node_h=float(self.cores_per_node),
                                    node_exclusive=self.node_exclusive)


def _merge(base: dict, over: dict) -> dict:
    """``over`` wins, one table deep: [slurm] in a project file adds to the machine's
    rather than replacing it."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


class SessionEnvelope(BaseModel):
    """What a call may do in the session — on a login node, in the foreground — instead of
    booking a job: so many cores for so many minutes. A script or an analysis whose
    resources fit runs here and costs nothing; one that does not is a job, priced and
    gated as one. The site's login-node policy, in two numbers; and the session's model
    tokens and study progress circuit breakers, held by the relay (server/relay.py)."""

    max_cores: int = Field(default=1, ge=1)
    max_minutes: int = Field(default=5, ge=1)
    #: the model tokens (input and output together) a session may spend through the relay,
    #: the client's requests and its shell's alike; the person raises it, never the model
    max_tokens: int = Field(default=20_000_000, ge=1)
    #: Qualified major.minor series for conducted Pi assignments.
    pi_series: str = Field(default="1.4", pattern=r"^\d+\.\d+$")
    #: the model tokens one episode of a native workflow (a lead turn sequence, a review, a
    #: diagnosis) may take, each token counted once: of every call, what its prompt adds to
    #: the call before it, and its answer. What the calls are billed, each whole prompt
    #: summed, counts toward the workflow's own total, ``max_tokens``
    max_episode_tokens: int = Field(default=400_000, ge=1)
    #: the model tokens one episode of a native workflow's lead may be billed: every call's
    #: whole prompt and its answer, summed. The episode's last call is the one this leaves
    #: room for, which offers no tool; the lead's next request starts a new session
    max_episode_billed: int = Field(default=1_500_000, ge=1)
    #: the uncached model tokens (input not read from prompt cache plus output) a session
    #: may spend before the relay pauses for the person
    max_uncached_tokens: int = Field(default=4_000_000, ge=1)
    #: consecutive forwarded model requests without a state-advancing ledger event or an
    #: active job before the relay opens the stall circuit
    max_stall_turns: int = Field(default=25, ge=1)
    #: repeated ledger refusals sharing one error code since the last advancing event
    #: before the relay opens the refusal circuit
    max_repeated_refusals: int = Field(default=4, ge=2)

    def ref(self) -> str:
        """How a call that ran in the session names this envelope on its ledger event:
        ``envelope:<cores>x<minutes>``."""
        return f"envelope:{self.max_cores}x{self.max_minutes}"


#: the harness a workflow role runs in where its settings name none
DEFAULT_HARNESS = "native"


class RoleLimits(BaseModel, extra="forbid"):
    """What one session of a role may use: the tokens each counted once
    (``max_episode_tokens`` unless given) and the model calls."""

    session_tokens: int | None = Field(default=None, ge=1)
    model_calls: int | None = Field(default=None, ge=1)


class RoleSettings(BaseModel, extra="forbid"):
    """Who fills one role of a workflow, ``[roles.<lead|critic|operator>]``: the model, the
    named endpoint that serves it and the harness it runs in. The critic and the operator
    take the lead's model and endpoint where theirs name none."""

    model: str | None = Field(default=None, min_length=1)
    endpoint: str | None = Field(default=None, min_length=1)
    harness: str = DEFAULT_HARNESS
    #: the reasoning effort, for a harness that takes one, as its model lists them
    effort: str | None = Field(default=None, min_length=1)
    #: the skills the role's ``skill_lookup`` lists and reads; unset, every one shipped
    skills: list[str] | None = None
    limits: RoleLimits = Field(default_factory=RoleLimits)


class SandboxSettings(BaseModel):
    """The session's sandbox, the person's to set: the directories a session may read beyond
    its study and its project directory (a shared data set, a colleague's prepared system),
    those it may write beyond its studies' ``workspace/`` and the session's temporary
    directory, and the mode. ``enforce`` confines the client with the kernel (Landlock and
    seccomp) and refuses to start where the kernel cannot; ``off`` runs it unconfined, said
    on every start and recorded in the ledger of every study the session touches. The file
    is read before the confinement and is not writable inside it."""

    read: list[Path] = Field(default_factory=list)
    write: list[Path] = Field(default_factory=list)
    mode: Literal["enforce", "off"] = "enforce"
    #: a model-written script booked as a job under ``enforce``: ``confined`` on the node by
    #: the sandbox module (a node whose kernel cannot ends the job before the script starts),
    #: or ``refused`` (SCRIPT_JOB_UNCONFINED) on a machine whose nodes cannot confine
    script_jobs: Literal["confined", "refused"] = "confined"


class MyrmidonConfig(BaseModel):
    gromacs_bin: str = executable_defaults()["gromacs_bin"]["default"]
    cpmd_bin: str = executable_defaults()["cpmd_bin"]["default"]
    mimicpy_bin: str = executable_defaults()["mimicpy_bin"]["default"]
    chimerax_bin: str = executable_defaults()["chimerax_bin"]["default"]
    # the headless renderer: VMD compiles a scene, POV-Ray (or VMD's own Tachyon) draws it
    vmd_bin: str = executable_defaults()["vmd_bin"]["default"]
    povray_bin: str = executable_defaults()["povray_bin"]["default"]
    # ligand parameters (AmberTools: antechamber, sqm, parmchk2; Open Babel beside it)
    acpype_bin: str = executable_defaults()["acpype_bin"]["default"]
    mpirun_bin: str = "mpirun"
    # mimicpy prepqm's interactive prompt: command that ends the session
    mimicpy_quit_cmd: str = "q"
    backend: str = "local"
    # the agent client `myrmidon client` starts here: a key in client_registry.py.
    # One flat key, so a project file can state it in a line (`init-project --client`
    # records it); without this field pydantic would drop the setting silently
    client: str = "claude"
    # also read under its alias `workspaces_root`, which config files and project files
    # may carry
    studies_root: Path = Path("studies")
    # the machine's measured paces, shared by every studies root on it: unset, beside the
    # machine config when one is read, else in the studies root (``pace_file``)
    pace_cache: Path | None = None
    # shell script that provides the engines (module loads, PATH); sourced by the
    # server/CLI process itself and by every sbatch script
    env_script: Path | None = None
    slurm: SlurmDefaults = Field(default_factory=SlurmDefaults)
    compute: ComputeDefaults = Field(default_factory=ComputeDefaults)
    session: SessionEnvelope = Field(default_factory=SessionEnvelope)
    sandbox: SandboxSettings = Field(default_factory=SandboxSettings)
    # by role name; the names, harnesses and skills are checked where a workflow starts
    # (server/agent/workflow.py ``check_roles``)
    roles: dict[str, RoleSettings] = Field(default_factory=dict)
    # which layers of input sets and protocols a session reads (knowledge/catalog.py): the
    # package's own pack ("engine"), the directory beside the machine config ("site"), the
    # project's ("project"). ["engine"] is a session on the shipped knowledge alone
    knowledge_layers: list[Literal["engine", "site", "project"]] = Field(
        default_factory=lambda: ["engine", "site", "project"])
    # the tools the model is shown (tools/profiles.yaml): "study", the supported
    # study surface, or "all", every tool whose engines are present. A tool the profile
    # does not show is not reachable by the model; the harness and `myrmidon call` reach it
    tool_profile: str = "study"
    # the criteria set (<name>@<version>) this lab judges its studies' claims against where a
    # spec names none; unset, the set the design's template names
    criteria_set: str | None = None

    @field_validator("backend")
    @classmethod
    def _known_backend(cls, name: str) -> str:
        return validate_backend(name)

    @property
    def pace_file(self) -> Path:
        """Where this machine's measured paces are kept and read."""
        return Path(self.pace_cache or self.studies_root / PACE_FILE).expanduser()

    @model_validator(mode="after")
    def _submissions_go_to_the_slurm_partition(self) -> MyrmidonConfig:
        self.compute._submit_partition = self.slurm.partition
        return self

    @classmethod
    def candidates(cls, path: Path | None = None) -> list[Path]:
        """The config files consulted, most specific first: an explicit path or
        $MYRMIDON_CONFIG alone; else the nearest project `.myrmidon.toml` at or above the
        working directory, then the machine config."""
        candidates: list[Path] = []
        if path is not None:
            candidates.append(path)
        elif env_path := os.environ.get("MYRMIDON_CONFIG"):
            candidates.append(Path(env_path))
        else:
            # the nearest project file at or above the working directory: a run from a
            # subdirectory of a project keeps its settings, including where its studies
            # live, instead of falling through to whatever the machine-wide pointer names
            for directory in (Path.cwd(), *Path.cwd().parents):
                project = directory / ".myrmidon.toml"
                if project.is_file():
                    candidates.append(project)
                    break
            candidates.append(Path.home() / ".config" / "myrmidon" / "config.toml")
        return candidates

    @classmethod
    def load(cls, path: Path | None = None) -> MyrmidonConfig:
        candidates = cls.candidates(path)
        data: dict = {}
        for candidate in reversed(candidates):
            # layered, least specific first: a project file states what differs here and
            # inherits the rest, so moving one key does not mean restating the engines,
            # the backend and the account.
            if candidate.is_file():
                loaded = _read_file(candidate)
                data = _merge(data, loaded)
                if "studies_root" in loaded:
                    data.pop("workspaces_root", None)
        env_overrides = {
            "gromacs_bin": os.environ.get("MYRMIDON_GROMACS_BIN"),
            "cpmd_bin": os.environ.get("MYRMIDON_CPMD_BIN"),
            "mimicpy_bin": os.environ.get("MYRMIDON_MIMICPY_BIN"),
            "chimerax_bin": os.environ.get("MYRMIDON_CHIMERAX_BIN"),
            "vmd_bin": os.environ.get("MYRMIDON_VMD_BIN"),
            "povray_bin": os.environ.get("MYRMIDON_POVRAY_BIN"),
            "acpype_bin": os.environ.get("MYRMIDON_ACPYPE_BIN"),
            "backend": os.environ.get("MYRMIDON_BACKEND"),
            "env_script": os.environ.get("MYRMIDON_ENV_SCRIPT"),
        }
        data.update({k: v for k, v in env_overrides.items() if v})
        machine = Path.home() / ".config" / "myrmidon" / "config.toml"
        if not data.get("pace_cache") and machine in candidates and machine.is_file():
            data["pace_cache"] = str(machine.parent / "pace.json")  # one per machine
        if data.get("env_script"):
            data["env_script"] = str(Path(str(data["env_script"])).expanduser())
        return cls.model_validate(data)

    @classmethod
    def from_file(cls, path: Path) -> MyrmidonConfig:
        """This file and nothing else: no project file, no machine config, no ``MYRMIDON_*``
        variable. A key the file leaves out takes the built-in default, never this
        machine's value; a missing file is an error, not an empty config."""
        path = Path(path).expanduser()
        if not path.is_file():
            raise ConfigError(f"config file not found: {path}")
        data = _read_file(path)
        if data.get("env_script"):
            data["env_script"] = str(Path(str(data["env_script"])).expanduser())
        return cls.model_validate(data)

    def to_toml(self) -> str:
        """The config as a file :meth:`from_file` reads back to an equal config. Keys at
        their default are written too, so the file states everything a session runs with."""
        return _toml(self.model_dump(mode="json", exclude_none=True))


def _read_file(path: Path) -> dict:
    """One config file's keys, with ``studies_root`` (or its alias ``workspaces_root``)
    made absolute relative to the file that says it, not to wherever it is run from."""
    try:
        loaded = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    if "workspaces_root" in loaded and "studies_root" not in loaded:
        loaded["studies_root"] = loaded.pop("workspaces_root")
    if "studies_root" in loaded:
        root = Path(str(loaded["studies_root"])).expanduser()
        if not root.is_absolute():
            root = path.resolve().parent / root
        loaded["studies_root"] = str(root)
    return loaded


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)  # a JSON string is a valid TOML basic string
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise ConfigError(f"cannot write {value!r} as a config value")


def _toml(data: dict, prefix: str = "") -> str:
    """Flat keys, then one table per nested model (``[compute]``, and below it
    ``[compute.partitions.batch]``) — the shape of every config file."""
    lines = [f"{k} = {_toml_value(v)}" for k, v in data.items()
             if not isinstance(v, dict) and (v is not None or not prefix)]
    for table, values in data.items():
        if isinstance(values, dict):
            lines += ["", f"[{prefix}{table}]", _toml(values, f"{prefix}{table}.").rstrip("\n")]
    return "\n".join(lines) + "\n"
