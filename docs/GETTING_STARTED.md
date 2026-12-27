# Getting started

Five steps from nothing to a finished study. Each step says what to run and what you should
see. A step that fails points to [Troubleshooting](#troubleshooting).

## 1. Install Myrmidon

```bash
conda create -n myrmidon python=3.11 -y && conda activate myrmidon
git clone https://github.com/13sachin/myrmidon myrmidon && cd myrmidon && pip install ".[analysis]"
myrmidon --version
```

Python 3.12 works too, unless you use MiMiCPy.

## 2. Install the engines and the agent

**On a workstation**, conda-forge has GROMACS and the ligand tools (AmberTools, acpype and
Open Babel) in one line, into the same environment:

```bash
conda install -c conda-forge gromacs ambertools acpype openbabel -y
```

**On a cluster**, use your site's modules. Put the `module load` lines in a script (one per
line, never piped); step 3 asks for its path, and every batch job sources it.

Myrmidon is tested with GROMACS 2021.6. Newer releases are expected to work but are not yet
verified; if a tool reports that it could not read a GROMACS program's output, please report
it as an issue with the GROMACS version (`myrmidon doctor` shows it).

**The agent client** is Pi:

```bash
npm install -g @earendil-works/pi-coding-agent
```

Claude Code, Qwen Code, Goose, Cursor and Codex work too; see [Other clients](#other-clients).

## 3. Configure the machine and your model

For a Claude Code or ChatGPT subscription, follow [Subscription clients](#subscription-clients)
instead of configuring a model endpoint. For Pi, start with the following command.

```bash
myrmidon setup --client pi --endpoint openrouter \
    --api-base https://openrouter.ai/api/v1 --key-env OPENROUTER_API_KEY
```

`setup` finds the scheduler, the engines and the agent, and asks only what it cannot find:
on a cluster the engine script, the partition and account, and where studies live (a
filesystem the compute nodes see). It writes three files under `~/.config/myrmidon/`:

| file | holds |
| --- | --- |
| `config.toml` | the machine: engines, scheduler, where studies live |
| `endpoints.toml` | your model servers (no secrets) |
| `secrets.env` | your keys, `chmod 600` |

Open `secrets.env` and fill in the key on the line `setup` wrote:

```bash
export OPENROUTER_API_KEY="sk-or-..."
```

**Any OpenAI-compatible server works**: an institutional vLLM, a local Ollama, Blablador.
Give it a name with `--endpoint`, or add it to `endpoints.toml` by hand:

```toml
[endpoints.cluster_vllm]
api_base = "https://llm.example.org/v1"
key_env = "CLUSTER_LLM_KEY"
context_window = 262144     # optional: what the server serves; Pi assumes 128k otherwise
```

Keys go only in `secrets.env`, never in `.bashrc` (batch jobs export it) or on a command line.

## 4. Check

```bash
myrmidon doctor       # should show ✓ gromacs, ✓ acpype, and pi as the agent
myrmidon endpoints    # each endpoint, and whether its key is set
```

## 5. Run a study

Make a project directory and start Pi in it on your model, as `ENDPOINT/MODEL`:

```bash
mkdir ~/trpcage && cd ~/trpcage
myrmidon --model openrouter/nvidia/nemotron-3.5-super-vl
```

The first time, Pi asks whether to trust the project's files: answer **yes**. Then ask for
the study.

### Example 1: a solvated peptide (minutes on a workstation)

> Set up Trp-cage (PDB 1L2Y) in water with Amber99SB-ILDN and TIP3P, neutralize,
> minimize, and run 10 ps of NVT at 300 K. Report the mean temperature and the protein
> backbone RMSD. Budget: 2 core-h.

### Example 2: a protein–ligand complex

Needs the ligand tools of step 2. The system is about 33,000 atoms: on one 48-core cluster
node it takes about twenty minutes and 15 core-h; on a workstation the 1 ns of production
takes hours.

> Set up the T4 lysozyme L99A–JZ4 complex (PDB 3HTB) in water with Amber99SB-ILDN for the
> protein and GAFF2 with AM1-BCC charges for the ligand. Equilibrate it with the protein
> and ligand restrained, then run 1 ns of unrestrained production at 300 K and 1 bar.
> Report the ligand heavy-atom RMSD in its pocket and the minimum protein–ligand distance
> over the production run. Budget: 64 core-h.

### What happens

1. **The agent builds the system** in the session: it fetches the structure, builds the
   topology, the box, the water and the ions. This costs no compute.
2. **It writes the mandate and stops.** A dialog shows what will run, what it costs and
   your budget as the ceiling. **Approve** it, or say what to change.
3. **It runs the jobs**, each checked against what you approved, and collects them as they
   end. You can close the terminal; `myrmidon` in the directory picks the study up again.
4. **It reports the numbers**, each parsed from the engine's output.

Afterwards:

```bash
myrmidon status     # the mandate and its spend, the jobs, what waits on you
myrmidon report     # report.md: every value with the event and file it came from
```

A study is a directory plus its ledger, `myrmidon.ledger.jsonl`. Copy it anywhere;
`myrmidon report` rebuilds the report from the ledger alone.

### The sandbox

`myrmidon` runs the agent's client inside a kernel sandbox (Landlock and seccomp, Linux):
the client, its file tools and its shell read the system, the project directory and its
studies, and write each study's `workspace/` and temporary session state. The launcher
allows TCP connections to the relay and tool server ports, plus the approval channel
when the client uses it. The kernel filters by port number, regardless of host, and
blocks Unix-domain and datagram sockets. Everything that books compute or changes a
study's records goes through the harness's tools, which run outside the sandbox, so the agent cannot submit a job, edit the
ledger or read your secrets from its shell. You widen it, never the agent, in
`~/.config/myrmidon/config.toml`:

```toml
[sandbox]
read = ["/data/shared-structures"]     # more directories the session may read
write = ["/data/my-notes"]             # more it may write
mode = "enforce"                       # "off" runs unconfined: said at start, recorded in the ledger

[session]
max_tokens = 20000000                  # the session's model tokens; /tokens N raises it
```

A kernel that cannot enforce the sandbox is a refusal to start that names what it lacks;
`mode = "off"` is then your explicit choice.

## Next

- **QM/MM**: [TUTORIAL.md](TUTORIAL.md) walks acetone in water from the classical box
  through MiMiC QM/MM dynamics to reference forces on its frames. It needs CPMD with MiMiC, a
  MiMiC-enabled GROMACS and `mimicpy` (`myrmidon doctor` lists them).
- **What a study directory, its ledger and its mandate hold**: [FORMATS.md](FORMATS.md).

## Troubleshooting

| what you see | what to do |
| --- | --- |
| Pi shows no Myrmidon tools | Answer yes when Pi asks to trust the project, or start once with `pi --approve`. `/mcp` in the session lists the server. |
| `doctor` shows GROMACS or acpype missing | Activate the `myrmidon` environment, or on a cluster check the engine script `setup` recorded (`env_script` in `config.toml`). |
| `endpoints` says the key is not set | Fill in the `export` line in `~/.config/myrmidon/secrets.env`. |
| `--model` is not found in Pi | Use the endpoint's name from `endpoints.toml`, then the model id the server lists: `myrmidon endpoints --json --refresh` shows both. |
| A tool refuses a call | The refusal names the problem and what to change; the agent reads it and adjusts. |
| A job seems stuck | `myrmidon status` in the project, or `myrmidon watch` to follow it line by line. |

`myrmidon workshop` lists every other command.

## Other clients

`myrmidon` starts the first installed of Pi, Hermes, Claude Code, Codex, Qwen Code and Goose.
`myrmidon setup` asks when more than one is installed, and `--client NAME` picks another
once. In clients other than Pi, approve the mandate with `myrmidon approve` at a terminal.

```bash
myrmidon init-project . --client qwen     # Qwen Code; the project remembers it
myrmidon mcp install --client goose       # Goose reads only its user config; once per machine
myrmidon mcp install --client hermes      # Hermes likewise
```

Run `myrmidon init-project . --client cursor` before opening Cursor by hand.

**Hermes support is in testing**: its plugin approves in the chat (`/approve`,
then `/approve yes`), but launching it on an open model through `myrmidon --model` is not
yet verified, so use Pi for open models.

Pi and Hermes reconcile the active study before each user turn, including a resumed
conversation. This look has a shared 20-second job-refresh budget and does not collect
outputs or submit jobs. Completed jobs remain uncollected until `job_status` collects them.
The delivered context includes the recorded position and observation times; a refresh
failure keeps the last-known state and names the failure. Hermes versions without a
user-turn identifier support only the initial-session look.
On later turns, identical position details are replaced by the exact path to the active
study's `STATUS.md`; current freshness and failures remain inline. Changed details, a
missing status file, or a failed status update keep the full snapshot.

Neither plugin wakes an idle client when a job changes. Observed transitions appear in
tool results or at the next user turn; the footer alone is not model context.

Pi's server entry supplies a measured 20,480-byte result limit. Oversized results retain
valid JSON summaries and a hash-checked recall location under the study's `observations/`.
Inline findings and errors also get durable references. `file_read` accepts `offset` and
`max_chars` for paging through full evidence. Pi's context hook retains historical/unresolved
references across compaction and session reloads. Only a complete successful recheck with
the same tool, parameters and input hashes supersedes a retained reference.

Both plugins capture request messages under `observations/` at their last inspectable
request hook, with observed compaction metadata. Hook tests verify those captures, not
remote model receipt or transformations after the hook. Hermes's compaction hook is
observational: retention in its compacted prompt remains unverified. Its result limit
depends on its active context budget, which the plugin cannot currently supply to the
server. Configure a measured limit with `serve --delivery-limit N --delivery-unit characters`
when available; no context-dependent limit is guessed automatically.

### Choose who fills each role of a workflow

`myrmidon workflow` conducts a study with three roles: the `lead` prepares and
interprets it, the `critic` reviews the proposal and the report, and the
`operator` diagnoses a stopped run. Name the model and the harness of each in
the project's `.myrmidon.toml` or the machine config:

```toml
[roles.lead]
model = "openai/study-model"
endpoint = "research"          # a name from endpoints.toml, or "none"
harness = "native"             # "native" (default), "pi" or "codex"

[roles.critic]
model = "openai/review-model"
skills = ["classical-md", "trajectory-analysis"]
limits = { session_tokens = 200000, model_calls = 8 }
```

A critic or operator that names no model or endpoint takes the lead's. A role
that names no harness runs in `native`. A role in `codex` runs in the Codex CLI on
the ChatGPT subscription ([Codex CLI](#other-clients) has the login and the release),
so it takes no endpoint; `effort` sets its reasoning effort, one its model lists
(default `medium`):

```toml
[roles.critic]
harness = "codex"
model = "gpt-6-luna"
effort = "high"
```
 With a lead model here, `workflow` needs
no `--model`. A table in the project file replaces the machine's table for the
same role.

`skills` lists the skills the role's `skill_lookup` offers. A request for another
one is refused. Shared topics stay readable, and without the key every shipped
skill is offered. `limits` bounds one session of the role: `session_tokens`
counts each token once, in place of `[session] max_episode_tokens`, and
`model_calls` defaults to 40 for the lead and 6 for a review. An operator keeps
its fixed allowance for one stopped run, which these can only lower. A call
starts only if the size of its request and its output cap fit in what is left, so
leave `session_tokens` room for them. A lead session that ends on a limit is followed
by a new one that starts from the study's record; after three in a row the study waits
for you. The study's own ceilings hold for every role.

A flag overrides the settings for that run. `--model` and `--endpoint` set the
lead's, `--max-turns` its model calls, `--critic-model`, `--critic-endpoint`, `--operator-model` and
`--operator-endpoint` the other roles', and `--runner` the harness of all three.
An unknown role, harness, endpoint or skill, or an endpoint or effort the role's
harness does not take, stops the command before any model call and lists the names it
could be.

`myrmidon status --study STUDY` lists the agent of each role with its sessions and
tokens, and the gaps: calls of a tool that does not exist or that the role is not
given, refused calls, and calls that kept failing for one reason. `--json` gives
both as [`agents` and `gaps`](FORMATS.md#workflow-journal).

### Conduct a workflow with Pi

A role runs in Pi with `harness = "pi"` in its settings, and every role with
`--runner pi`. Install the Pi 1.4
npm CLI and Node on Linux with Landlock and seccomp. Put `pi` on PATH or set
`MYRMIDON_PI_BIN` to its executable. In a source checkout with the development
dependencies installed, run `python scripts/check_client.py pi` to check this
installation against a local scripted endpoint. A skipped probe supplies no
evidence. The check reports the highest verified level and its observations.

Set the pin and budgets in the project's `.myrmidon.toml` or machine config.
The pin is major.minor. Only the qualified 1.4 series is accepted. Keep the
same series throughout a comparison.

```toml
[session]
pi_series = "1.4"
max_tokens = 20000000
max_episode_tokens = 400000
max_episode_billed = 1500000
max_uncached_tokens = 4000000
```

For example, configure a Chat Completions route in `endpoints.toml` beside
the machine config. Substitute your server URL and the bounds it enforces.
Keep the key in Myrmidon's secrets store under the name in `key_env`.
The relay resolves it without requiring a shell export.

```toml
[endpoints.research]
api_base = "https://models.example.org/v1"
key_env = "RESEARCH_API_KEY"
context_window = 131072
max_output_tokens = 4096
```

Use a route that enforces the input window, honors `max_tokens` and returns
usage. The relay reserves the entire window plus the output cap before each
call and retains the reservation if usage is uncertain. Here the first call
needs room for 135,168 tokens. The study ceiling covers every role and resume.
The following command uses a server offering `study-model`.

```bash
myrmidon workflow "Prepare and review the study" --runner pi --endpoint research --model study-model --max-turns 40
```

The command first names its study on stderr as `new` or `existing`. A project
without studies gets a new one. If the project already holds studies, the command
lists them and exits 2 until you name one with `--study`. To start another, run
`myrmidon study create NAME --description "..."` and pass that name.

Each assignment starts a fresh offline RPC process. Only the scoped MCP tools
and the metered route are available. Pi's own tools, project context, user
plugins, automatic retries and compaction are disabled. The normal workflow
catalogue can include the typed `script_run` tool. A restricted benchmark
must exclude it. This check qualifies conducted use only.

The command prints one JSON object with the workspace, verdicts, role usage
and any blocker. An unsigned proposal stops with `needs_researcher`,
`awaits_approval: true` and exit 4. Review and approve it separately. Resume
with the printed workspace in place of `STUDY`.

A lead that needs a choice only you can make during setup stops the same way, with
the question as `blocker` and `awaits_approval: false`. `myrmidon status --study
STUDY --json` shows the question under `attention` with the command that records your
answer in its `hint`: set the `ANSWER_1` (or later) variable it names to your words
and run it. Then resume, and the setup goes on with your answer. Until you answer, a
resume repeats the question and asks no model.

```bash
myrmidon workflow --resume --study STUDY --runner pi --endpoint research --model study-model --max-turns 40
```

Completion exits 0. The assignment ID in the study's
`.myrmidon/transcripts/lead.jsonl` links the exact Pi version to the
[workflow journal](FORMATS.md#workflow-journal), tool outcomes and charges.

### Subscription clients

Install the CLI you want on your PATH. On an unconfigured machine, run
`myrmidon setup --client claude` or `myrmidon setup --client codex` and leave the
endpoint name blank. Keep `[sandbox] mode = "enforce"`. Run the login commands
from your own terminal, outside a client session.

**Claude Code** uses a long-lived subscription token. Run these commands once.

```bash
claude setup-token
chmod 600 ~/.config/myrmidon/secrets.env
vi ~/.config/myrmidon/secrets.env
```

Add `CLAUDE_CODE_OAUTH_TOKEN=YOUR_TOKEN` in the editor, replacing `YOUR_TOKEN` with
the printed token. The relay reads this file directly. Do not source it. Repeat when
the token expires. In a trusted project, choose an interactive or a single-turn launch.

```bash
myrmidon client --client claude
myrmidon client --client claude --headless "Use study_open to describe this project."
```

**Codex CLI** uses a file-backed ChatGPT login. Select ChatGPT when prompted.

```bash
codex login -c 'cli_auth_credentials_store="file"'
```

For a machine without a browser, add `--device-auth`. The relay reads the access token
and account ID from `$CODEX_HOME/auth.json` (default `~/.codex/auth.json`). It does
not refresh the token. If authentication expires, repeat the login and start a new
session. No manual MCP installation is needed.

```bash
myrmidon client --client codex
myrmidon client --client codex --headless "Use study_open to describe this project."
```

Both clients get a fresh configuration directory. The model can read the session
tokens for the local bridge and relay, and use the subscription through that relay
while the session runs. The login files and the approval channel stay outside.
Approve a mandate in a separate terminal. Client history and trust prompts do not
carry over to the next launch. The study ledger persists.

The relay counts streamed Codex usage. It reserves an estimated output allowance
before calling the ChatGPT backend. A long response can exceed that estimate and
take the session over its token ceiling before the next request is stopped.

## Cluster notes

- `setup` reads each partition's node size and billing from the scheduler, so a job is
  priced as its partition bills it. Run `setup` again when the machine changes.
- One setting caps any single submission whatever was approved: `block_core_h` in
  `config.toml`.
- MiMiC needs equal CPMD ranks per node: `coupled_launch = "multi-prog"` with
  `srun_args = ["--distribution=cyclic:cyclic"]` places them so under SLURM.

### GPU stages on Slurm

Set `gpus` to a positive integer on a GROMACS dynamics stage. A ligand placement
spec can set `refinement.gpus` and `releases.gpus` independently for both
candidates. Omit the count or use zero for the usual CPU run.

Put `studies_root` and scratch storage on filesystems visible from the compute
nodes. Use `env_script` to load modules and set the executable search path.
Point `gromacs_bin` at a GPU-enabled MPI build. For ligand placement, provide
ACPYPE (`acpype_bin`), AmberTools, Open Babel and ChimeraX (`chimerax_bin`).
Install the analysis extras and configure the model endpoint separately.

Check the partition and account, physical cores and devices per node, time limit
and tariff with the operator. Supply a launch profile and confirm the billing rule
after discovery. A GPU request needs an explicit partition with a known price.
The first booking uses `unmeasured_walltime_min` as a floor within the partition
limit. Subsequent runs can use a measured pace for the same layout and density
settings.

Here a shared partition charges one core-hour per physical core and eight per GPU
for each hour. Use `max` instead of `sum` if only the larger charge applies.
The allocation requests the total GPU count with `--gpus`.

```toml
backend = "slurm"
gromacs_bin = "gmx_mpi"

[slurm]
account = "project"

[compute]
gpu_partition = "accelerated"
unmeasured_walltime_min = 15

[compute.partitions.accelerated]
cores_per_node = 16
gpus_per_node = 4
max_walltime_min = 60
node_exclusive = false
cpu_weight = 1
gpu_weight = 8
billing_rule = "sum"

[compute.partitions.accelerated.gpu]
allocation = "gpus"
launcher = "srun"
ranks_per_gpu = 1
threads_per_rank = 2
offload = { nb = "gpu", pme = "cpu" }
```

This exclusive partition charges 48 core-hours for a node for an hour, including
all its GPUs. It requests typed devices per node with `--gres` and binds them in
the launch step. Both examples run on one node. Replace the illustrative type,
binding and offload choices with ones supported by the machine and engine.

```toml
backend = "slurm"
gromacs_bin = "gmx_mpi"

[slurm]
account = "project"

[compute]
gpu_partition = "dedicated"
unmeasured_walltime_min = 20

[compute.partitions.dedicated]
cores_per_node = 32
gpus_per_node = 4
max_walltime_min = 120
node_exclusive = true
billed_per_node_h = 48

[compute.partitions.dedicated.gpu]
allocation = "gres"
gpu_type = "fast"
launcher = "srun"
srun_args = ["--gpu-bind=closest"]
ranks_per_gpu = 2
threads_per_rank = 4
offload = { nb = "gpu", pme = "cpu", bonded = "gpu", update = "auto" }
```

Use a launcher that accepts the same task and thread options as `srun`. PSI/J
supports the generic count with its standard launch. Use native Slurm for typed
GRES or custom step binding. Verify device visibility and actual offload in the
GROMACS log of a short approved run before relying on the profile.
