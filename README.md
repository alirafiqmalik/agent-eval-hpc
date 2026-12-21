# Agent Eval HPC

**Configure agent experiments. Run them on Unity HPC. Inspect every trial.**

[![Checks](https://github.com/alirafiqmalik/agent-eval-hpc/actions/workflows/checks.yml/badge.svg)](https://github.com/alirafiqmalik/agent-eval-hpc/actions/workflows/checks.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Harbor 0.24.0](https://img.shields.io/badge/Harbor-0.24.0-0F766E)](pyproject.toml)

A modular evaluation framework built on **Harbor**, with **Apptainer sandboxes**, **local model serving**, and a **Unity HPC runner**. Experiment folders bring together datasets, agent settings, prompts, resource requests, and scoring tools. Harbor supplies the job and task formats; this repository connects them to cluster execution and inspectable results.

[Quick start](#quick-start) · [Architecture](#architecture) · [Experiments](#experiments) · [Run on Unity](#run-on-unity) · [Run on Modal](#run-on-modal) · [Results](#results-and-traceability) · [Extend](#add-an-experiment)

## What is implemented

| Capability | Implementation |
| --- | --- |
| **Experiments as configuration** | Harbor job YAML plus per-experiment agent, sandbox, and runner files; [validation](src/agentic_eval/jobs.py) checks the job schema and task layout. |
| **One execution interface** | The [CLI](src/agentic_eval/cli.py) supports local execution and cluster planning, submission, status, cancellation, and artifact retrieval. |
| **Shared inference, isolated trials** | The [allocation script](src/runners/unityhpc/jobs/task.sh) builds or reuses a sandbox image, starts the model server, and launches Harbor. |
| **Accountable cluster runs** | The [runner](src/runners/unityhpc/adapter.py) handles execution identities, resource budgets, source attestation, and downloaded artifact receipts. |
| **Inspectable evaluation** | Experiment tools export trajectories and score summaries; the [collector](scripts/unity_eval.py) checks completion and hardware receipts. |
| **Long-running research campaigns** | Verus SpecGym includes [smoke and control audits](experiments/verus_specgym_reproduce/tools/audit.py), [sharded campaigns](experiments/verus_specgym_reproduce/tools/campaign.py), and [completed-trial checkpoints](experiments/verus_specgym_reproduce/checkpointed.yaml). |

## Architecture

```mermaid
flowchart TB
    subgraph CONFIG["01 / Configure and submit"]
        direction LR
        E["Experiment<br/>YAML + tasks"]
        CLI["agentic-eval<br/>Validate and submit"]
        U["Unity controller<br/>Plan and schedule"]
        E --> CLI --> U
    end

    subgraph HPC["02 / Execute on Unity HPC"]
        direction LR
        H["task.sh + Harbor<br/>Prepare trials"]
        A["Apptainer<br/>Agent workspaces"]
        M["vLLM<br/>Local inference"]
        V["Verifier<br/>Feedback + rewards"]
        H --> A
        A <--> M
        A --> V
    end

    O["Run artifacts<br/>Trajectories + scores"]
    CONFIG --> HPC --> O

    classDef config fill:#eff6ff,stroke:#2563eb,color:#172554
    classDef execution fill:#f0fdfa,stroke:#0f766e,color:#134e4a
    classDef artifact fill:#fff7ed,stroke:#c2410c,color:#7c2d12
    class E,CLI,U config
    class H,M,A,V execution
    class O artifact
    style CONFIG fill:#f8fafc,stroke:#cbd5e1,color:#0f172a
    style HPC fill:#f8fafc,stroke:#cbd5e1,color:#0f172a
```

The diagram follows the default cluster path in [`unity.py`](src/agentic_eval/unity.py), [`adapter.py`](src/runners/unityhpc/adapter.py), [`task.sh`](src/runners/unityhpc/jobs/task.sh), and [`launch.py`](src/agentic_eval/launch.py). Local `agentic-eval run` invokes Harbor directly. Selected Verus profiles also support a separate model-serving allocation.

## Quick start

Use a Linux development environment with Git, Make, and either uv 0.11.2 or Python 3 with venv support. Run these commands from the repository root:

```bash
git clone https://github.com/alirafiqmalik/agent-eval-hpc.git
cd agent-eval-hpc

make setup
source .venv/bin/activate
make check
make validate
```

[`make setup`](scripts/setup.sh) installs Python 3.12 and the locked development dependencies, including Harbor. It can bootstrap uv into `.cache/setup-tools/`. The checks and validation above run locally without allocating cluster resources. Executing an experiment additionally requires its sandbox and model runtime.

Validate the second experiment or inspect the CLI:

```bash
make validate EXPERIMENT=experiments/verus_specgym_reproduce/job.yaml
agentic-eval --help
```

## Experiments

| Experiment | Included tasks | Agent and evaluation |
| --- | ---: | --- |
| [HumanEval starter](experiments/unityhpc-starter-experiment) | **164** Python tasks | Qwen Coder with Qwen3.5-9B; hidden-test grading, a two-task smoke job, and per-trial trajectories. |
| [Modal starter](experiments/modal-starter-experiment) | **4** tasks | Oracle and Qwen Coder with Qwen3-0.6B; a CPU probe, a GPU kernel probe, and two HumanEval tasks check the full Modal path with few model tokens. |
| [Verus SpecGym](experiments/verus_specgym_reproduce) | **581** specification tasks | SWE-agent with local inference; syntax checks, precondition/postcondition soundness and completeness, verifier controls, and campaign analysis. |
| [Telecom-QA-basicRAG](experiments/Telecom-QA-basicRAG) | **10,573** telecom questions (generated locally) | Qwen3 4B-32B under closed-book, basic RAG and an offline Telco-RAG port over the 3GPP Rel-18 corpus; TeleQnA option grading and a gpt-oss-120b pairwise judge for DeepSpecs-QA. |

Task counts come from the committed [HumanEval task folders](experiments/unityhpc-starter-experiment/tasks/humaneval) and [Verus manifest](experiments/verus_specgym_reproduce/tasks/manifest.json). Verus model suites, upstream revisions, execution limits, and reproduction deviations are recorded in [`reproduction.yaml`](experiments/verus_specgym_reproduce/reproduction.yaml).

### A view into the included dataset

![Distribution of Codeforces difficulty ratings for the 581 committed Verus SpecGym tasks, generated by the repository's analysis code](.github/assets/specgym-ratings.png)

This is **dataset composition**, not model performance. The image is generated by [`dataset_figures()`](experiments/verus_specgym_reproduce/tools/eval/plots.py) from the committed task metadata. To regenerate the analysis without running a model, use uv on your PATH, or `.cache/setup-tools/bin/uv` if setup bootstrapped it:

```bash
uv run --locked --group plots python \
  experiments/verus_specgym_reproduce/tools/eval/plots.py \
  experiments/verus_specgym_reproduce/output/dataset-preview --dataset-only
```

The image is written to `output/dataset-preview/results/figure-10-ratings.png` within the Verus experiment. Model comparison plots require complete scored campaign artifacts; this README does not report benchmark scores.

## Configuration at a glance

A complete, small job from the starter's [`smoke.yaml`](experiments/unityhpc-starter-experiment/smoke.yaml):

```yaml
job_name: unityhpc-starter-smoke
n_attempts: 1
n_concurrent_trials: 1
environment:
  type: singularity
agents:
  - name: qwen-coder
    model_name: Qwen/Qwen3.5-9B
datasets:
  - path: experiments/unityhpc-starter-experiment/tasks/humaneval
    task_names: [HumanEval_0, HumanEval_1]
```

| Change | Edit |
| --- | --- |
| Dataset, selected tasks, attempts, trial concurrency | `experiments/<name>/job.yaml` |
| Model and agent settings | `experiments/<name>/agent/agent-config.yaml` and the job's agent entry |
| Instructions and skills | `experiments/<name>/agent/prompts/system.md` and `agent/skills/` |
| GPU/CPU request, memory, wall time, serving command | `experiments/<name>/runner.yaml` |
| Sandbox dependencies | `experiments/<name>/sandbox/sandbox.def` |
| Controller address, runtime path, model cache (per user, untracked) | `src/runners/unityhpc/connections/local.yaml` |
| GPU type, partitions, QoS, retries (shared) | `src/runners/unityhpc/connections/<profile>.yaml` |
| Grading and result processing | `experiments/<name>/tools/` |

## Run on Unity

Cluster execution requires a reachable **Unity HPC controller**, an account with access to the selected partitions, and a prepared cluster runtime with Harbor, the model-serving dependencies, and Apptainer/Singularity. Local setup does not install that cluster runtime.

The tracked profiles in `src/runners/unityhpc/connections/` hold only shared Unity settings: GPU type, constraint, partitions, QoS, and retries. Your controller address and cluster paths go in an untracked `local.yaml`, which every profile merges. Create it from the [template](src/runners/unityhpc/connections/local.example.yaml):

```bash
cp src/runners/unityhpc/connections/local.example.yaml src/runners/unityhpc/connections/local.yaml
# Set controller_url and runtime_root. Verus SpecGym also uses model_cache and workspace_lease.
```

Environment variables override the file for a single shell:

```bash
export UNITYHPC_CONTROLLER_URL="http://127.0.0.1:8301"
export UNITYHPC_RUNTIME_ROOT="/absolute/path/to/your/prepared/runtime"
export UNITYHPC_LOCAL_CONFIG="/path/to/another/local.yaml"   # optional
```

Use the Unity controller's current inventory and telemetry to select available resources, then align the experiment's `runner.yaml` with your connection profile. Committed hardware profiles describe particular deployments; inspect them before submitting.

Plan a two-task smoke job, then submit and collect it:

```bash
agentic-eval plan experiments/unityhpc-starter-experiment/smoke.yaml \
  --run-id starter-smoke-001 \
  --runner-config src/runners/unityhpc/connections/config.yaml

make evaluate \
  EXPERIMENT=experiments/unityhpc-starter-experiment/smoke.yaml \
  RUN_ID=starter-smoke-001 \
  RUNNER_CONFIG=src/runners/unityhpc/connections/config.yaml
```

`plan` contacts the controller for a plan. `evaluate` submits, waits, fetches artifacts, and verifies completion. Use a new `RUN_ID` for each new submission.

| Operation | Command |
| --- | --- |
| Submit without waiting | `make submit RUN_ID=<id> EXPERIMENT=<job.yaml>` |
| Inspect cluster state | `make status RUN_ID=<id>` |
| Fetch artifacts | `make fetch RUN_ID=<id> EXPERIMENT=<job.yaml>` |
| Resume collection after an interruption | `make collect RUN_ID=<id> EXPERIMENT=<job.yaml>` |
| Cancel a run | `agentic-eval cancel --run-id <id> --runner-config <connection.yaml>` |
| Back up finished runs to Drive | `make backup EXPERIMENT=<job.yaml>` |
| List the project's published attempts | `agentic-eval results --runner-config <connection.yaml>` |
| Read one verified result file | `agentic-eval read --run-id <id> --task-id evaluation --attempt 1 --path <file> --output <dir> --runner-config <connection.yaml>` |

A new profile can opt in to controller-managed storage with `project_id: agentic-sfv`, `storage_bytes`, `result_bytes` and, optionally, `result_storage` (`auto`, the default, `local` or `gdrive`). The runner forwards each key that the profile sets. Do not add these keys to the profile of a submitted run: attestation and collection compare against the profile. The controller freezes the storage choice when it accepts the campaign; use a new run ID to change it. `results` lists the attempts of `project_id` page by page. `read` downloads one file through the controller and checks its size and SHA-256 against the listed receipt, for local and Drive results alike.

Experiments listed under `drive_backup` in `local.yaml` back up each run to Google Drive through rclone after fetch. The backup only adds files, checks Drive's SHA-256 of each one, and writes a receipt to `output/.drive-backup/`. `python -m runners.unityhpc.backup restore` downloads a payload into a new folder and verifies it.

The restored run contains the archives and their provenance. Run collection to regenerate local scoring summaries from those archives.

Pass the same `RUNNER_CONFIG=<connection.yaml>` to each Make command when using a custom connection. For local execution, `make run RUN_ID=<id> EXPERIMENT=<job.yaml>` uses Harbor on the current machine and requires a usable sandbox image and model endpoint. The CLI also accepts `run --base-url`.

## Run on Modal

The [Modal runner](src/runners/modalcloud/adapter.py) needs only a Modal account: run `modal token new` once (the token goes to `~/.modal.toml`). `make setup` installs the Modal client with Harbor.

`submit` uploads a byte-stable bundle (the project files and the experiment folder) to a Modal Volume, records the request in a Modal Dict, deploys the [orchestrator app](src/runners/modalcloud/app.py), and spawns one Function call. The call runs [`task.py`](src/runners/modalcloud/jobs/task.py): it starts vLLM in a GPU sandbox with an HTTPS tunnel and a per-run API key, checks the GPU with `nvidia-smi`, and runs Harbor. Each trial runs in its own Modal sandbox. The experiment's `runner.yaml` sets the model server GPU and image; each `task.toml` sets the trial sandbox resources.

```bash
make evaluate RUNNER=modal \
  EXPERIMENT=experiments/modal-starter-experiment/job.yaml \
  RUN_ID=modal-starter-003
```

`status`, `fetch`, `collect`, and `agentic-eval cancel --runner modal` take the same `RUNNER=modal`. Cancel also stops every sandbox tagged with the run ID.

## Results and traceability

```text
experiments/<name>/output/<run-id>/
├── logs/                         Harbor jobs and per-trial artifacts
│   └── trajectory.jsonl          Combined agent trace
└── results/
    ├── summary.json              Scores, trial counts, completion, errors
    ├── runtime.json              Package versions, model ID, agent version
    └── evaluation-manifest.json  Collection status and artifact receipts
```

[`post_run()`](src/agentic_eval/launch.py) invokes each experiment's trajectory exporter and summarizer. The cluster script records runtime versions; `make evaluate` and `make collect` write the evaluation manifest. The manifest ties collection to source and request digests, Slurm job IDs, hardware verification, and downloaded artifacts.

Check `complete`, `expected_total`, and `errors` before interpreting scores. The Verus [summarizer](experiments/verus_specgym_reproduce/tools/eval/summarize.py) retains infrastructure failures and missing evaluator evidence; its [plotting pipeline](experiments/verus_specgym_reproduce/tools/eval/plots.py) requires one scored attempt for each of the 581 tasks per model. Completed-trial checkpoints preserve finished work across allocations; they do not resume an unfinished agent conversation.

Run outputs, built `.sif` images, and local caches are [excluded from Git](.gitignore). Dataset files and experiment configurations are versioned; evaluation artifacts are collected separately.

## Add an experiment

Copy the starter into `experiments/<name>/`, update its job name and task paths, and configure the agent, sandbox, runner, and grading tools. Update sandbox image paths in the copied `task.toml` files and the generator's `IMAGE` constant to point to the new experiment. Keep Harbor's existing job and task formats. A new experiment lives in its own folder; shared orchestration stays in `src/`.

```text
experiments/<name>/
├── job.yaml                      Harbor job and dataset selection
├── runner.yaml                   Resource request and model server
├── agent/
│   ├── agent-config.yaml
│   ├── prompts/system.md
│   └── skills/
├── sandbox/sandbox.def           Versioned Apptainer recipe
├── tasks/<benchmark>/<task>/
│   ├── instruction.md
│   ├── task.toml
│   ├── environment/
│   ├── tests/
│   └── solution/solve.sh
└── tools/
    ├── verifier/                 Templates copied into generated tasks
    ├── trajectory/export.py
    └── eval/summarize.py
```

Use the [HumanEval generator](experiments/unityhpc-starter-experiment/tasks/generate.py) or [Verus importer](experiments/verus_specgym_reproduce/tasks/generate.py) as concrete examples. If you change a verifier template, regenerate the corresponding tasks. Finish with:

```bash
make check
make validate EXPERIMENT=experiments/<name>/job.yaml
```

## Development and provenance

[`make check`](Makefile) runs pytest, Ruff linting, and formatting checks. [GitHub Actions](.github/workflows/checks.yml) runs the same checks plus starter validation. The [tests](tests) cover job validation, runner behavior, local serving, cleanup, collection, and Verus evaluation logic.

Built on [Harbor](https://github.com/laude-institute/harbor), with datasets from [HumanEval](https://github.com/openai/human-eval) and [Verus SpecGym](https://github.com/formal-verif-is-cool/verus-spec-gym). Dataset revisions and import logic are recorded in the linked generators and reproduction configuration. The Verus experiment includes an [upstream license](experiments/verus_specgym_reproduce/LICENSE); a repository-wide license has not been selected.

For questions or reproducible bug reports, use the [issue tracker](https://github.com/alirafiqmalik/agent-eval-hpc/issues) and include the experiment path, command, and relevant error output.
