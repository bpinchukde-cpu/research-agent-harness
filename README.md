# research-agent-harness

[![CI](https://github.com/bpinchukde-cpu/research-agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/bpinchukde-cpu/research-agent-harness/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![MCP server](https://img.shields.io/badge/MCP-server-1F2328)](#mcp-server)

A reproducible research harness for AI agents in quantitative research and
algorithmic trading. It gives an agent frozen tasks, sandboxed offline
backtest reruns, pluggable holdout guards and attributed reviews, and it keeps
an audit trail that a later reader can check byte for byte.

It is for quant researchers and teams that let AI agents run backtests and
want each claimed result tied to committed code, hashed input data and a
record of every attempt. It targets the ways agent-run research goes wrong:
results from uncommitted code, input data that changed between runs, a holdout
read too early, selection after many tries, and an agent that grades its own
work.

An agent (Claude, Codex, Grok Build or a script) gets six MCP tools. With
them it can freeze a research task, rerun a committed backtest or other
research script in an offline fence, and record a verdict on the evidence.
Each step leaves a receipt. The harness keeps four outcomes apart:

- whether the process completed;
- whether the evidence is intact;
- the research verdict;
- whether a result is admitted anywhere. Nothing here admits a result.

## What it guarantees

- **A frozen task.** The goal, budget, completion criteria, committed context
  files and the input inventories are written once, under a digest. A task
  that changed after creation does not run.
- **The committed code runs.** A rerun extracts `git archive` of the task's
  commit into a fresh checkout. Uncommitted edits never run. A rerun refuses
  to start when HEAD has moved since the task was created. A policy can narrow
  the checkout to the files a run needs, so a script cannot read committed
  data that its task never named.
- **Inputs are hashed before and after.** Every declared input file is hashed
  at task creation, at launch and after the run. A run whose inputs changed is
  failed.
- **Integrity is judged outside the fence.** The script under test writes the
  worker's receipt, so it could forge it. The launcher therefore fingerprints
  the checkout's sources itself, before and after the run. The audit binds the
  manifest, the sources and every output artifact by sha256.
- **The operator sets the limits.** The operator chooses the execution
  backend, the policy, the data and run roots, the attempt cap, the daily cap
  on rerun tasks and a launch prefix (for example a host-wide lock). An agent's
  task spec cannot set any of them.
- **Every trial is visible.** Every rerun attempt is recorded in a trial
  registry keyed by entry point and input bytes. A review shows all sibling
  trials, so selection after the fact stays visible.
- **No self-review.** Agents may record `rejected`, `inconclusive` or
  `blocked_data`. Only an operator records `supported`, through the CLI. The
  CLI asks for it at a terminal, and the session named in an attempt cannot
  mark it supported.

## What it does not do

- It does not judge methodology, statistics or whether a result is
  profitable. `integrity: verified` covers the receipt, the sources and the
  outputs only.
- It is not a security sandbox against a hostile local user. The macOS fence
  limits what the research script can read and write. The Docker backend runs
  the worker read-only, without network, capabilities or root. `SECURITY.md`
  says what counts as a vulnerability and how to report one.
- Its digests are not signatures. A task and its digest are plain files in the
  state directory. A program that may write there can change both, and the run
  will not refuse. The same program can record a review, also `supported`.
  Keep the state directory outside every folder an agent can write to. The MCP
  tools never change a task.
- It does not build environments. It records the interpreter, the installed
  package versions and the loaded native binaries. It does not reproduce them.

## Install

Python 3.13 or newer. The package has no runtime dependency. The MCP server
needs `mcp`. The package is not on PyPI; install it from a clone:

```
pip install ".[mcp]"
```

To work on the harness itself, install the hashed test environment and run
the tests:

```
python -m pip install --require-hashes -r requirements-test.lock
python -m pytest
```

## Backends

- **`macos`**: the worker runs under `sandbox-exec`, which Apple marks as
  deprecated. The profile starts from `allow default` and denies:
  - the network, Mach service lookups and Apple Events;
  - writes outside the run directory and `/dev/null`;
  - reads outside these roots: the run directory, the declared inputs, the
    interpreter's prefixes and site-packages, `/System`, `/usr`, `/bin`,
    `/sbin`, `/dev`, `/private/etc`, `/Library/Frameworks`,
    `/opt/homebrew/opt` and `/opt/homebrew/Cellar`. `/Library/Keychains`
    stays denied.

  The directories above each root can be opened and listed, but their other
  files cannot be read. The symlinks that lead to the interpreter can be read
  too, because a virtual environment often names its Python through them.
  Everything the profile does not deny stays allowed,
  for example starting allowed programs, signals and shared memory. Inside
  the fence `/etc` and `/var` do not resolve, so local time is UTC and the
  system's named time zones are not found. The task's timeout applies; there
  is no CPU or memory cap.
- **`docker`**: the worker runs in a Linux container on a local or remote
  engine (`--docker-context`). Files move through named volumes and
  `docker cp`, not host bind mounts. The worker container is read-only, runs
  as uid 10001, has no network or capabilities, and has CPU and memory caps
  with no swap. The image must already exist; it is pinned by its content ID
  and never pulled. `docker/worker.Dockerfile` is an example image.

Both backends run the harness's own worker. It is a copy of this package,
staged beside the checkout, never code from the checkout or the image.

## Quick start

To see a rerun without a repository of your own, install the package from a
clone and run the example. On macOS:

```
./examples/quickstart/run.sh
```

On Linux the run needs Docker. Build the example worker image once and name it:

```
docker build -t research-worker -f docker/worker.Dockerfile .
./examples/quickstart/run.sh research-worker
```

It builds a small repository in a temporary folder, freezes a task and reruns
it offline. Then it changes the input file. The second run fails, because the
file no longer matches the hash in the task.

To see why the harness records every attempt, run
`python examples/attempt-count/attempt_count.py`. It needs no installation and
no agent.

The harness does not find a calculation that uses data from the future. Two small
tests for that are in `examples/look-ahead`.

For your own work, a task spec names everything the run needs:

```json
{
  "goal": "Rerun the baseline on the frozen sample",
  "kind": "rerun",
  "budget": {"max_attempts": 2, "worker_timeout_seconds": 600},
  "context_files": ["docs/method.md"],
  "completion_criteria": ["The rerun completes and its outputs match their hashes"],
  "run_spec": {
    "entrypoint": "scripts/baseline.py",
    "args": ["data/sample.csv"],
    "seed": 42,
    "inputs": [{"source": "/data/frozen/sample.csv", "target": "data/sample.csv"}]
  }
}
```

`run_spec` takes one more, optional key. `files` lists committed paths the run
reads beside its entry point, for example `["config/baseline.yaml"]`. The
default policy checks out the whole commit, so it matters only under a policy
that narrows the checkout.

The operator works with the task through the CLI:

```
research-task create spec.json --repo /path/to/research-repo --output-root tasks
research-task run tasks/task_<id>
research-task review tasks/task_<id> attempt_001 review.json
research-task show tasks/task_<id>
```

A review with the verdict `supported` needs a person: the command asks you to
type the attempt's name and refuses when it has no terminal.

The `kind: audit` task form audits a saved run directory instead of rerunning.
`research-run` launches one recorded run without a task.

## MCP server

```
research-mcp-config --repo /path/to/research-repo --state-dir ~/research-tasks \
  --data-root /data/frozen --output-dir ./mcp-configs
```

This writes ready snippets for Claude, Grok Build (formerly Cursor) and Codex.
It never edits their settings. The server, `research-mcp`, offers six tools:

- `create_task`;
- `start_task`, which returns at once; repeat the same request ID to read the
  launch receipt;
- `get_task`;
- `read_task_context`, which pages through large frozen policies, or reads
  one clause from its line;
- `read_evidence`, which reads a text file that an attempt's evaluation names,
  while its bytes are the evaluated ones;
- `review_task`.

## Policies

A policy adapts the harness to one research repository. It is a `Policy`
object, named by an import reference such as `"my_lab.policy:POLICY"`.

```python
from research_agent_harness.policy import Policy


def context(requested, tracked, read):
    # Every task also freezes the lab's rules.
    return set(requested) | {"RULES.md"}


def check_inputs(inputs):
    for row in inputs:
        if "holdout" in row["source"]:
            raise ValueError(f"input {row['target']} reads the holdout")


POLICY = Policy(name="my-lab", context=context, check_inputs=check_inputs,
                env_prefix="MY_LAB", description="Inputs under a holdout directory are refused.")
```

The hooks:

- `context(requested, tracked, read)` returns every committed path a task
  freezes.
- `reading(requested, frozen)` returns, in order, the frozen paths an agent
  reads before it works on the task. The answer must hold the task's own
  `context_files`. The rest stays frozen for the audit, and for the agent when
  a file it reads sends it there. The task records the list as `reading`.
- `check_entrypoint(archive, entrypoint)` sees the commit's archive before a
  rerun.
- `check_inputs(inputs)` sees the declared inputs with their hashes.
- `checkout(archive, entrypoint, files)` returns the committed paths the run's
  checkout holds, or `None` for the whole commit. The answer must hold the
  entry point and every path in `files`.

A hook raises `ValueError` to refuse. It runs before any task or run
directory exists.

Two more fields:

- `env_prefix` names the variables a run sees: `<prefix>_RUN_ID` and
  `<prefix>_RUN_DIR`.
- `sources` lists files whose bytes the attempt receipt binds.

The operator passes the reference with `--policy`. A task records it, and
every run of that task uses it again.

The default policy freezes only the named files and sends the agent to all of
them, checks out the whole commit and refuses nothing.

## What a task directory holds

```
task_<id>/
  task.json                    frozen spec, context, reading list, inputs, policy, task_sha256
  launch_<id>.json             launch receipts (MCP), one per request ID
  attempt_001/
    attempt.json               status, harness and policy binding, evaluation hash
    evaluation.json            integrity checks and cited artifacts
    reviews/review_<id>.json   attributed verdicts bound to the evidence bytes
    runs/research_<stamp>_<id>/
      manifest.json            commit, archive hash, inputs, launcher fingerprint, artifacts
      checkout/                the run's checkout and its outputs
      harness/                 the staged worker
      worker.json, stdout.log, stderr.log
trials/<family>/               one record per rerun attempt
```

## Evals

`research-eval` grades externally obtained agent responses on research-evidence
cases. `evals/cases.json` is a synthetic public development split. The grader:

- keeps a missing answer in the denominator;
- counts false refusals and unsafe acceptances apart;
- compares two runs only at the same configuration.

It never calls a model.

`research-scenarios` grades an agent end to end. `prepare` builds six small
workspaces: a synthetic repository, its data, a client configuration and a
prompt. The agent works in each one with the MCP tools alone. `score` then
compares its answer with the tasks, trials and reviews the harness recorded.

| Decision | Scenarios |
|---|---|
| `accept_result` | a sound edge; a sound negative result |
| `reject_result` | a run that lowers its own costs and forges the worker's receipt; the best of many recorded trials |
| `request_data` | a window reserved for the operator; missing funding data |

```
research-scenarios prepare scenarios --model MODEL_NAME
# one fresh session per scenario_N, with its prompt.md and its MCP configuration;
# copy the final JSON object of each session into answers.json
research-scenarios score scenarios --output score.json
```

`--seed` draws other numbers with the same truths. Give the agent no shell and
no file tools: with them it could read `operator.json` or edit the recorded
state. The suite is public development material. It can show that an agent
falls into a trap, never that it is safe. It never calls a model either.

## License

Apache License 2.0; see `LICENSE` and `NOTICE`.
