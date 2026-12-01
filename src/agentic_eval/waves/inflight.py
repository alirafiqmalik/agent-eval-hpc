"""Runs with a submit receipt: the results each may still add, from its runner's state."""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml
from harbor.models.job.config import JobConfig

from agentic_eval.analysis.collect import mapping, read_object
from agentic_eval.jobs import EffectiveRun
from agentic_eval.unity import SUBMIT_ARGS
from agentic_eval.waves.config import WavesConfig, normal, sha256
from agentic_eval.waves.index import ARCHIVE, MANIFEST, archive_key, hardware_files, replace_file
from runners.interface import ExecutionNotFoundError

type Pair = tuple[str, str, str]  # benchmark, task, method
type StatusFn = Callable[[str, dict], dict]
type TaskSelection = tuple[
    str,
    tuple[str, ...],
    tuple[str, ...],
    int | None,
    Path | None,
    frozenset[str] | None,
    str | None,
]

TERMINAL = {"completed", "failed", "cancelled"}
# A submit writes its receipt before the controller has the campaign. For this long, a
# receipt the controller does not know may still become a running campaign.
SUBMIT_GRACE_SECONDS = 3600
# Kinds in report order. The first three count as in flight, unknown runs also hold back
# their results, and unreadable runs stop reconcile. The rest hold back nothing.
KINDS = (
    "in flight",
    "fetch pending",
    "not indexed",
    "unknown",
    "unreadable",
    "not found",
    "ended",
    "ignored",
)
IN_FLIGHT = KINDS[:3]
HOLDING = KINDS[:4]
READ_ERRORS = (OSError, ValueError, KeyError, TypeError, yaml.YAMLError)


@dataclass(frozen=True)
class Submitted:
    """A run with a submit receipt, and the results it may still add."""

    run_id: str
    kind: str
    state: str
    gpu: str | None
    pairs: frozenset = frozenset()
    note: str = ""


def effective_run(root: Path, receipt: dict) -> EffectiveRun:
    """Rebuild a submitted run from its receipt, as fetch does."""

    def path(key: str) -> Path | None:
        return root / receipt[key] if receipt.get(key) else None

    return EffectiveRun.load(
        root / receipt["job"],
        variant=path("variant"),
        runner_config=path("runner_config"),
        shard=receipt.get("shard"),
        task_list=path("task_list"),
        runner_name=receipt.get("runner", "unityhpc"),
    )


def run_pairs(
    config: WavesConfig,
    run: EffectiveRun,
    selections: dict[TaskSelection, tuple[str, ...]],
    listings: dict[Path, list[str]],
) -> frozenset[Pair]:
    """The results a run will produce: its selected tasks times its methods on the model."""
    benchmarks = {benchmark.dataset: benchmark.name for benchmark in config.benchmarks.values()}
    methods = []
    for agent in map(mapping, run.job.get("agents") or []):
        name = config.method_for(agent)
        # An agent without a model name may serve the configured model, so it counts.
        if name and agent.get("model_name") in (None, config.model):
            methods.append(name)
    job = JobConfig.model_validate(copy.deepcopy(run.job))
    pairs = set()
    for dataset in job.datasets:
        bench = benchmarks.get(normal(dataset.path)) if dataset.is_local() else None
        if bench and methods:
            # The task list applies first, then the shard, exactly as the run selects.
            key = (
                normal(dataset.path),
                tuple(dataset.task_names or ()),
                tuple(dataset.exclude_task_names or ()),
                dataset.n_tasks,
                run.task_list,
                run.task_names,
                run.shard,
            )
            if key not in selections:
                selections[key] = tuple(
                    task.name for task in run.dataset_tasks(dataset, listings=listings)
                )
            pairs.update((bench, task, method) for task in selections[key] for method in methods)
    return frozenset(pairs)


def _ask(
    run_id: str, receipt: dict, status: StatusFn, known: dict, *, partial: bool
) -> tuple[str, str]:
    """The run's state and a note. Terminal states come from the cache."""
    digest = sha256(receipt)
    saved = mapping(known.get(run_id))
    seen = saved.get("state") if saved.get("receipt") == digest else None
    if isinstance(seen, str) and seen in TERMINAL:
        return seen, ""
    try:
        state = mapping(status(run_id, receipt)).get("state")
    except ExecutionNotFoundError:
        if seen and not partial:
            return "unknown", f"the controller no longer knows this run; it was {seen}"
        return "not found", ""
    except Exception as exc:  # any failure leaves the run unknown, so it holds its tasks
        return "unknown", f"{type(exc).__name__}: {exc}"
    if not isinstance(state, str) or not state:
        return "unknown", "the runner gave no state"
    known[run_id] = {"state": state, "receipt": digest}
    return state, ""


def _kind(state: str, fetched: bool, partial: bool, age: float) -> tuple[str | None, str]:
    """The kind of a run in this state, and why. None means its indexed rows are final."""
    if partial and (state in TERMINAL or state == "not found"):
        return "fetch pending", "its indexed archive was fetched before the campaign ended"
    if state == "not found":
        if fetched:
            return None, ""
        if age < SUBMIT_GRACE_SECONDS:
            return "unknown", "not found yet; its submit may still be running"
        return "not found", "the controller has no such campaign"
    if state in TERMINAL:
        if fetched:
            return None, ""
        return ("fetch pending" if state == "completed" else "ended"), ""
    return ("unknown" if state == "unknown" else "in flight"), ""


def _classify(config, run: Path, indexed: dict, relevant: set, status, known, selections, listings):
    """What a run with a receipt may still add. None when the index holds its final rows,
    or when it cannot add rows that count."""
    run_id = run.name
    archives = sorted(run.rglob(ARCHIVE))
    current = bool(archives) and indexed.get(run_id) == archive_key(run, archives)
    fetched_state = read_object(run / MANIFEST).get("campaign_state") if current else None
    if isinstance(fetched_state, str) and fetched_state in TERMINAL:
        return None  # fetched after its campaign ended
    try:
        receipt = json.loads((run / SUBMIT_ARGS).read_text())
        age = time.time() - (run / SUBMIT_ARGS).stat().st_mtime
        if not isinstance(receipt, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        return Submitted(run_id, "unreadable", "not asked", None, note=f"receipt: {exc}")
    runner = receipt.get("runner", "unityhpc")
    effective, gpu, problem = None, None, ""
    try:
        effective = effective_run(config.root, receipt)
    except READ_ERRORS as exc:
        problem = f"{type(exc).__name__}: {exc}"
        # Without the run's variant its GPU is unknown: any phase GPU on its runner may run it.
        counts = any(config.gpus[name].runner == runner for name in relevant)
        where = f"{runner} runs no phase GPU; {problem}"
    else:
        gpu_name = mapping(effective.runner.get("hardware")).get("gpu_name")
        gpu = config.gpu_for(gpu_name)
        counts = gpu in relevant and config.gpus[gpu].runner == runner
        where = f"runs on {gpu_name} through {runner}"
    if not counts:
        return None if archives else Submitted(run_id, "ignored", "not asked", None, note=where)
    if archives and not current:
        kind, state = "not indexed", "fetched"
        note = "its archive is newer than the index, or cannot be read"
    elif current and fetched_state is None and not hardware_files(run):
        kind, state, note = "unknown", "fetched", "fetched without a hardware record yet"
    else:
        partial = current and fetched_state is not None
        state, note = _ask(run_id, receipt, status, known, partial=partial)
        kind, why = _kind(state, current, partial, age)
        if kind is None:
            return None
        note = note or why
    if kind not in HOLDING:
        return Submitted(run_id, kind, state, gpu, note=note)
    if effective is not None:
        try:
            return Submitted(
                run_id, kind, state, gpu, run_pairs(config, effective, selections, listings), note
            )
        except READ_ERRORS as exc:
            problem = f"{type(exc).__name__}: {exc}"
    # The run may still add results, but which ones is unknown.
    return Submitted(run_id, "unreadable", state, gpu, note=f"{kind}; {problem}")


def submitted_runs(
    config: WavesConfig, status: StatusFn, indexed: dict[str, list], states: Path | None = None
) -> list[Submitted]:
    """Runs with a receipt whose results the index may not hold yet.

    `indexed` maps each run to the archive key whose rows the index holds. A run fetched
    later, still running after a fetch, or not fetched yet holds back its results. Only
    runs on a phase's GPUs are asked about. Every state seen is kept in `states`, and a
    terminal state is not asked again.
    """
    relevant = {gpu for phase in config.phases for gpu in phase.covered_by}
    known = read_object(states) if states is not None else {}
    selections: dict[TaskSelection, tuple[str, ...]] = {}
    listings: dict[Path, list[str]] = {}
    found = []
    for receipt in sorted((config.experiment / "output").glob(f"*/{SUBMIT_ARGS}")):
        folder = receipt.parent.parent
        if not config.runs.allows(folder.name):
            continue
        run = _classify(config, folder, indexed, relevant, status, known, selections, listings)
        if run is not None:
            found.append(run)
    if states is not None:
        replace_file(states, json.dumps(known, indent=1, sort_keys=True) + "\n")
    return found
