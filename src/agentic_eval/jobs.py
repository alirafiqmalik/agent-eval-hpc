"""Resolve a Harbor run and check its selected local tasks."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

import yaml
from harbor.models.job.config import DatasetConfig, JobConfig

TASK_PARTS = ("instruction.md", "task.toml", "environment", "tests")
CONFIG_ENV = {
    "job": "EVAL_JOB_CONFIG",
    "agent": "EVAL_AGENT_CONFIG",
    "runner": "EVAL_RUNNER_CONFIG",
}
# Registry name to each runner's default connection profile.
DEFAULT_CONNECTIONS = {
    "unityhpc": Path("src/runners/unityhpc/connections/config.yaml"),
    "modal": Path("src/runners/modalcloud/connections/config.yaml"),
}
DEFAULT_CONNECTION = DEFAULT_CONNECTIONS["unityhpc"]
BASE_DATASETS = "_eval_inherit_datasets"


def repository_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "experiments").is_dir():
            return candidate
    raise ValueError("job file is outside the repository")


def _mapping(data, label: str) -> dict:
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a mapping")
    return data


def _read(path: Path) -> dict:
    return _mapping(yaml.safe_load(path.read_text()), str(path))


def _merge(base: dict, overlay: dict) -> dict:
    merged = base.copy()
    for key, value in overlay.items():
        previous = merged.get(key)
        merged[key] = (
            _merge(previous, value)
            if isinstance(previous, dict) and isinstance(value, dict)
            else value
        )
    return merged


def _repo_relative(root: Path, path: Path) -> Path:
    try:
        return (root / path).resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path must be inside the repository: {path}") from exc


def _shard(value: str | None) -> slice:
    if value is None:
        return slice(None)
    if match := re.fullmatch(r"([0-9]+)/([0-9]+)", value):
        index, total = map(int, match.groups())
        if index < total:
            return slice(index, None, total)
    raise ValueError("shard must be I/N with 0 <= I < N")


def add_selection_args(command: argparse.ArgumentParser) -> None:
    command.add_argument("--variant", type=Path)
    command.add_argument("--shard")
    command.add_argument("--task-list", type=Path)


@dataclass(frozen=True)
class EffectiveRun:
    root: Path
    path: Path
    job: dict
    agent: dict
    runner: dict
    connection: Path
    shard: str | None
    task_list: Path | None
    task_names: frozenset[str] | None
    environment: dict[str, str]
    # Set on the node from a Unity task archive: the folder that holds the unpacked tasks,
    # and the task names the archive holds under each repository-relative dataset path.
    task_root: Path | None = None
    archived_tasks: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        variant: Path | None = None,
        runner_config: Path | None = None,
        shard: str | None = None,
        task_list: Path | None = None,
        runner_name: str = "unityhpc",
    ) -> EffectiveRun:
        path = path.resolve()
        root = repository_root(path)
        experiment = path.parent
        overlay = _read(variant) if variant is not None else {}
        if unknown := overlay.keys() - {*CONFIG_ENV, "connection"}:
            raise ValueError(f"unknown variant sections: {sorted(unknown)}")
        connection = DEFAULT_CONNECTIONS[runner_name]
        if runner_config is not None:
            connection = runner_config
        elif "connection" in overlay:
            value = overlay["connection"]
            if not isinstance(value, str) or not value or Path(value).is_absolute():
                raise ValueError("variant connection must be a repository-relative path")
            connection = _repo_relative(root, Path(value))

        configs = {}
        env = {}
        for section, config_path in (
            ("job", path),
            ("agent", experiment / "agent/agent-config.yaml"),
            ("runner", experiment / "runner.yaml"),
        ):
            base = _read(config_path) if section == "job" or config_path.is_file() else {}
            variable = CONFIG_ENV[section]
            config = base
            if raw := os.environ.get(variable):
                config = _mapping(json.loads(raw), variable)
                if section == "job" and config.pop(BASE_DATASETS, False):
                    config["datasets"] = base["datasets"]
                env[variable] = raw
            if variant is not None:
                changes = _mapping(overlay.get(section, {}), f"variant {section}")
                config = _merge(config, changes)
                payload = config.copy()
                if section == "runner":
                    # Bundle settings are read at submit and never reach the remote run.
                    payload.pop("unity_bundle", None)
                if section == "job" and any(
                    isinstance(dataset, dict) and dataset.get("task_names")
                    for dataset in config.get("datasets") or []
                ):
                    if config["datasets"] != base.get("datasets"):
                        raise ValueError("use --task-list instead of inline variant task_names")
                    del payload["datasets"]
                    payload[BASE_DATASETS] = True
                env[variable] = json.dumps(payload)
            configs[section] = config

        if shard is None:
            shard = os.environ.get("EVAL_SHARD")
        _shard(shard)
        if shard is not None:
            env["EVAL_SHARD"] = shard
        if task_list is None and (raw_list := os.environ.get("EVAL_TASK_LIST")):
            task_list = Path(raw_list)
        task_names = None
        if task_list is not None:
            task_list = _repo_relative(root, task_list)
            task_names = frozenset(
                line.strip() for line in (root / task_list).read_text().splitlines() if line.strip()
            )
            env["EVAL_TASK_LIST"] = task_list.as_posix()
        return cls(
            root,
            path,
            configs["job"],
            configs["agent"],
            configs["runner"],
            (root / connection).resolve(),
            shard,
            task_list,
            task_names,
            env,
        )

    @property
    def has_selection(self) -> bool:
        return self.shard is not None or self.task_list is not None

    def task_path(self, path: Path) -> Path:
        """Where a repository-relative task or dataset path is on this machine."""
        if self.task_root is None:
            return self.root / path
        return self.task_root / _repo_relative(self.root, path)

    def dataset_tasks(
        self, dataset: DatasetConfig, *, listings: dict[Path, list[str]] | None = None
    ) -> list[Path]:
        """Select a dataset's tasks. `listings` caches folder listings across calls."""
        base = self.task_path(dataset.path)
        if self.task_root is not None:
            # The archive's names are the task folders the bundle would hold.
            relative = base.relative_to(self.task_root).as_posix()
            names = list(self.archived_tasks.get(relative, ()))
        elif not base.is_dir():
            raise ValueError(f"dataset path does not exist: {base}")
        elif listings is not None and base in listings:
            names = listings[base]
        else:
            names = [child.name for child in base.iterdir() if (child / "task.toml").is_file()]
            if listings is not None:
                listings[base] = names
        patterns = dataset.task_names or []
        if any(Path(name).name != name or name in (".", "..") for name in patterns):
            raise ValueError("invalid task name in dataset task_names")
        tasks = sorted(names)
        if patterns:
            exact = set(patterns)
            globs = [pattern for pattern in patterns if any(c in pattern for c in "*?[")]
            tasks = [
                task
                for task in tasks
                if task in exact or any(fnmatch(task, pattern) for pattern in globs)
            ]
            if not tasks:
                raise ValueError(f"dataset task_names matched no tasks: {base}")
        if dataset.exclude_task_names:
            tasks = [
                task
                for task in tasks
                if not any(fnmatch(task, pattern) for pattern in dataset.exclude_task_names)
            ]
        tasks = tasks[: dataset.n_tasks]
        if not tasks and not self.has_selection:
            raise ValueError(f"dataset contains no tasks: {base}")
        if self.task_names is not None:
            tasks = [task for task in tasks if task in self.task_names]
        return [base / task for task in tasks[_shard(self.shard)]]

    def validated_job(self) -> JobConfig:
        job = JobConfig.model_validate(copy.deepcopy(self.job))
        if not job.datasets and not job.tasks:
            raise ValueError("job config names no datasets or tasks")
        if self.has_selection and (job.tasks or any(not d.is_local() for d in job.datasets)):
            raise ValueError("shard and task list require a job with only local datasets")
        selected = False
        for dataset in job.datasets:
            if dataset.is_local():
                tasks = self.dataset_tasks(dataset)
                selected |= bool(tasks)
                for task in tasks:
                    _require_task(task)
        if self.has_selection and not selected:
            raise ValueError("task selection is empty across all datasets")
        for task in job.tasks:
            if task.path is not None and task.git_url is None:
                _require_task(self.task_path(task.path))
        return job


def load_job(path: Path) -> JobConfig:
    return JobConfig.model_validate(_read(path))


def _require_task(path: Path) -> None:
    missing = [part for part in TASK_PARTS if not (path / part).exists()]
    if missing:
        raise ValueError(f"{path} is missing {', '.join(missing)}")


EXPERIMENT_FILES = (
    "runner.yaml",
    "agent/agent-config.yaml",
    "agent/prompts/system.md",
    "tools/verifier/test.sh",
    "tools/verifier/grade.py",
    "tools/trajectory/export.py",
    "tools/eval/summarize.py",
)


SANDBOX_RECIPES = ("sandbox.def", "Dockerfile")


def validate_experiment(path: Path, *, run: EffectiveRun | None = None) -> JobConfig:
    """Load the Harbor job and require the experiment files around it."""
    job = validate_job(path, run=run)
    experiment = path.resolve().parent
    missing = [name for name in EXPERIMENT_FILES if not (experiment / name).is_file()]
    # Apptainer backends build sandbox.def; Docker-image backends such as Modal build a Dockerfile.
    if not any((experiment / "sandbox" / name).is_file() for name in SANDBOX_RECIPES):
        missing.append(" or ".join(f"sandbox/{name}" for name in SANDBOX_RECIPES))
    if missing:
        raise ValueError(f"{experiment} is missing {', '.join(missing)}")
    return job


def validate_job(path: Path, *, run: EffectiveRun | None = None) -> JobConfig:
    """Load the job and require every selected local task to be present."""
    return (run or EffectiveRun.load(path)).validated_job()
