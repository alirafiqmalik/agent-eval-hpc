"""Freeze each benchmark's tasks into ordered chunks. Wave k is chunk k of every benchmark."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tomllib
from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from harbor.models.job.config import JobConfig

from agentic_eval.jobs import EffectiveRun
from agentic_eval.waves.config import Benchmark, WavesConfig, canonical, normal, sha256

PLAN_VERSION = 1
MISSING = object()


def _few(names: list[str]) -> str:
    return ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")


def benchmark_tasks(config: WavesConfig, benchmark: Benchmark) -> list[str]:
    """The sorted tasks the benchmark's job selects before any task list or shard."""
    run = EffectiveRun.load(benchmark.job, variant=config.base_variant)
    job = JobConfig.model_validate(copy.deepcopy(run.job))
    datasets = [normal(dataset.path) for dataset in job.datasets if dataset.is_local()]
    if job.tasks or len(job.datasets) != 1 or datasets != [benchmark.dataset]:
        # A campaign task list must select from every dataset of its job.
        raise ValueError(
            f"{benchmark.job.name} with {config.base_variant.name} must list exactly one "
            f"dataset, {benchmark.dataset}"
        )
    return [task.name for task in run.dataset_tasks(job.datasets[0])]


def _fields(path: Path) -> dict:
    text = path.read_bytes()
    if path.suffix == ".toml":
        return tomllib.loads(text.decode())
    if path.suffix == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def _lookup(data, key: str):
    for part in key.split("."):
        if not isinstance(data, dict) or part not in data:
            return MISSING
        data = data[part]
    return data


def task_strata(root: Path, benchmark: Benchmark, tasks: list[str]) -> dict[str, list[str]]:
    """Group tasks by the values of the stratify keys. Without keys, one stratum holds all."""
    stratify = benchmark.chunks.stratify
    if stratify is None:
        return {"[]": list(tasks)}
    found = Counter()
    strata: dict[str, list[str]] = {}
    for task in tasks:
        path = root / benchmark.dataset / task / stratify.file
        try:
            data = _fields(path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"cannot read stratify fields from {path}: {exc}") from exc
        values = []
        for key in stratify.keys:
            value = _lookup(data, key)
            found[key] += value is not MISSING
            values.append(None if value is MISSING else value)
        strata.setdefault(canonical(values).decode(), []).append(task)
    if absent := [key for key in stratify.keys if not found[key]]:
        raise ValueError(
            f"{benchmark.name}: no {stratify.file} has {', '.join(absent)}; "
            "use dotted names for nested fields, such as metadata.category"
        )
    return strata


def stratified_order(seed: int, benchmark: str, strata: dict[str, list[str]]) -> list[str]:
    """Shuffle each stratum with its own seed, then merge the strata by fractional rank.

    The task at position i of a stratum of n tasks ranks at (i + 1/2) / n, so every
    prefix of the merged order holds each stratum close to its share of the benchmark.
    """
    ranked = []
    for stratum, tasks in strata.items():
        key = sha256([seed, benchmark, stratum])
        shuffled = sorted(tasks, key=lambda task: hashlib.sha256(f"{key}/{task}".encode()).digest())
        size = len(shuffled)
        ranked += [
            (Fraction(2 * i + 1, 2 * size), stratum, task) for i, task in enumerate(shuffled)
        ]
    return [task for _, _, task in sorted(ranked)]


def random_chunks(order: list[str], first: int, step: float) -> list[list[str]]:
    """The first chunk holds `first` tasks. Each later chunk holds `step` of the benchmark."""
    size = max(1, math.ceil(round(step * len(order), 6)))
    bounds = [0, min(first, len(order))]
    while bounds[-1] < len(order):
        bounds.append(min(bounds[-1] + size, len(order)))
    return [order[start:end] for start, end in zip(bounds, bounds[1:], strict=False)]


def list_chunks(benchmark: Benchmark, tasks: list[str]) -> list[list[str]]:
    """One chunk per task list. Together the lists must hold each task exactly once."""
    known = set(tasks)
    owner: dict[str, str] = {}
    chunks = []
    for path in benchmark.chunks.lists:
        names = dict.fromkeys(
            line.strip() for line in path.read_text().splitlines() if line.strip()
        )
        if not names:
            raise ValueError(f"{path} names no tasks")
        if unknown := sorted(set(names) - known):
            raise ValueError(
                f"{path} names {len(unknown)} tasks outside {benchmark.name}: {_few(unknown)}"
            )
        if repeated := sorted(name for name in names if name in owner):
            raise ValueError(
                f"{path} repeats {len(repeated)} tasks of {owner[repeated[0]]}: {_few(repeated)}"
            )
        owner.update(dict.fromkeys(names, path.name))
        chunks.append([task for task in tasks if task in names])
    if left := [task for task in tasks if task not in owner]:
        raise ValueError(f"the lists of {benchmark.name} leave out {len(left)} tasks: {_few(left)}")
    return chunks


def rubric_tasks(chunks: list[list[str]], stratum_of: dict[str, str], count: int) -> list[str]:
    """The first `count` tasks of each stratum, in plan order."""
    taken = Counter()
    chosen = []
    for task in (task for chunk in chunks for task in chunk):
        stratum = stratum_of.get(task, "")
        if taken[stratum] < count:
            taken[stratum] += 1
            chosen.append(task)
    return chosen


def build_plan(config: WavesConfig) -> dict:
    benchmarks = {}
    for benchmark in config.benchmarks.values():
        tasks = benchmark_tasks(config, benchmark)
        chunking = benchmark.chunks
        strata = None
        if chunking.kind == "all":
            chunks = [tasks]
        elif chunking.kind == "lists":
            chunks = list_chunks(benchmark, tasks)
        else:
            strata = task_strata(config.root, benchmark, tasks)
            order = stratified_order(config.seed, benchmark.name, strata)
            chunks = random_chunks(order, chunking.first, chunking.step)
        stratum_of = {task: name for name, members in (strata or {}).items() for task in members}
        entry = {
            "dataset": benchmark.dataset,
            "job": benchmark.job.relative_to(config.root).as_posix(),
            "tasks": len(tasks),
            "chunks": chunks,
            "rubric": rubric_tasks(chunks, stratum_of, benchmark.rubric_per_stratum),
        }
        if chunking.stratify is not None:
            grouped: dict[str, list[str]] = {}
            for task in (task for chunk in chunks for task in chunk):
                grouped.setdefault(stratum_of[task], []).append(task)
            entry["strata"] = grouped
        benchmarks[benchmark.name] = entry
    count = max(len(entry["chunks"]) for entry in benchmarks.values())
    plan = {
        "version": PLAN_VERSION,
        "experiment": config.name,
        "config_sha256": config.sha256,
        "seed": config.seed,
        "model": config.model,
        "benchmarks": benchmarks,
        "waves": [
            {
                "wave": wave + 1,
                "tasks": {
                    name: len(entry["chunks"][wave])
                    for name, entry in benchmarks.items()
                    if wave < len(entry["chunks"])
                },
            }
            for wave in range(count)
        ],
    }
    plan["sha256"] = sha256(plan)
    return plan


def write_plan(plan: dict, path: Path) -> Path:
    """Write the plan once. An existing plan file is never replaced."""
    taken = f"plan file exists: {path}; pass --out with a new path"
    if path.exists():
        raise ValueError(taken)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}-") as staged:
        staged.write(canonical(plan) + b"\n")
        staged.flush()
        os.chmod(staged.name, 0o644)
        try:
            os.link(staged.name, path)
        except FileExistsError:
            raise ValueError(taken) from None
    return path


def load_plan(path: Path, config: WavesConfig | None = None) -> dict:
    """Read a plan and check its hash, and that it covers the configured benchmarks."""
    try:
        plan = json.loads(path.read_text())
    except FileNotFoundError:
        raise ValueError(f"no plan at {path}; run waves plan first") from None
    except ValueError as exc:
        raise ValueError(f"cannot read plan {path}: {exc}") from None
    if not isinstance(plan, dict):
        raise ValueError(f"cannot read plan {path}: expected a JSON object")
    body = {key: value for key, value in plan.items() if key != "sha256"}
    if plan.get("version") != PLAN_VERSION or plan.get("sha256") != sha256(body):
        raise ValueError(f"plan {path} does not match its sha256; write a new plan")
    if not (
        isinstance(plan.get("benchmarks"), dict)
        and isinstance(plan.get("waves"), list)
        and all(isinstance(plan.get(key), str) for key in ("config_sha256", "experiment", "model"))
    ):
        raise ValueError(f"plan {path} is missing fields or has invalid field types")
    for name, entry in plan["benchmarks"].items():
        if not (
            isinstance(entry, dict)
            and isinstance(entry.get("dataset"), str)
            and isinstance(entry.get("chunks"), list)
            and all(
                isinstance(chunk, list) and all(isinstance(task, str) for task in chunk)
                for chunk in entry["chunks"]
            )
        ):
            raise ValueError(f"plan {path} has an invalid benchmark entry: {name}")
    for benchmark in config.benchmarks.values() if config else ():
        frozen = plan["benchmarks"].get(benchmark.name)
        if frozen is None or frozen["dataset"] != benchmark.dataset:
            raise ValueError(f"plan {path} has no {benchmark.name} on {benchmark.dataset}")
    return plan
