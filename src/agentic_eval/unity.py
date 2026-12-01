"""Turn one Harbor job file into a Unity execution request."""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import yaml
from harbor.models.job.config import JobConfig

from agentic_eval.jobs import EffectiveRun
from runners.discovery import load_runner
from runners.interface import ExecutionRequest

HARDWARE_KEYS = ("id", "gpu_count", "allocated_cpus", "allocated_memory_mb")
GPU_KEYS = ("gpu_name", "gpu_memory_mb")
# Folders the controller never ships. .cache also holds the staged bundles.
UNSTAGED = (".git", ".venv", ".cache")


def validate_runner(experiment: dict) -> tuple[dict, int]:
    """Check the effective runner config and return its allocation settings."""
    if "prepare_command" in experiment and not isinstance(experiment["prepare_command"], str):
        raise ValueError("runner.yaml prepare_command must be a string")
    hardware = experiment.get("hardware")
    if type(hardware) is not dict or any(key not in hardware for key in HARDWARE_KEYS):
        raise ValueError("runner.yaml requires a hardware mapping")
    if type(hardware["gpu_count"]) is not int or hardware["gpu_count"] < 0:
        raise ValueError("runner.yaml requires a nonnegative integer gpu_count")
    if hardware["gpu_count"] and any(hardware.get(key) in (None, "") for key in GPU_KEYS):
        raise ValueError("a GPU allocation requires gpu_name and gpu_memory_mb")
    walltime = experiment.get("walltime_seconds")
    server = experiment.get("model_server")
    if type(walltime) is not int or walltime <= 0:
        raise ValueError("runner.yaml requires a positive walltime_seconds")
    if type(server) is not dict:
        raise ValueError("runner.yaml requires a model_server mapping")
    mode = server.get("mode", "local")
    if mode not in ("local", "none"):
        raise ValueError("model_server.mode must be local or none")
    port = server.get("port")
    context = server.get("context_length")
    command = server.get("command")
    if mode == "local" and (
        type(port) is not int or port <= 0 or type(context) is not int or context <= 0
    ):
        raise ValueError("model_server requires a positive port and context_length")
    placeholders = ("{model}", "{port}", "{context_length}")
    if mode == "local" and (
        type(command) is not str or any(token not in command for token in placeholders)
    ):
        raise ValueError("model_server.command must include {model}, {port}, and {context_length}")
    return hardware, walltime


def request_for(
    root: Path,
    job_path: Path,
    run_id: str,
    runner_config: Path | None = None,
    walltime_seconds: int | None = None,
    *,
    run: EffectiveRun | None = None,
) -> ExecutionRequest:
    """Package the repository and ask the cluster to run this job with Harbor."""
    run = run or EffectiveRun.load(job_path, runner_config=runner_config)
    if run.root != root.resolve():
        raise ValueError("job file is outside the repository")
    job = run.validated_job()
    hardware, walltime = validate_runner(run.runner)
    connection = yaml.safe_load(run.connection.read_text())
    attempts = connection.get("max_attempts") if type(connection) is dict else None
    if type(attempts) is not int:
        raise ValueError("runner connection requires an integer attempt count")
    return ExecutionRequest(
        run_id,
        stage_bundle(run, job, run_id),
        ("bash", "src/runners/unityhpc/jobs/task.sh", run.path.relative_to(run.root).as_posix()),
        ("harbor-jobs.tar.gz",),
        hardware,
        walltime if walltime_seconds is None else walltime_seconds,
        attempts,
        run.environment,
    )


def stage_bundle(run: EffectiveRun, job: JobConfig, run_id: str) -> Path:
    """Link the repository into .cache/unity-bundles/<run_id> with only this run's tasks.

    The controller ships every file under the bundle path, up to 256 MiB, and the
    generated benchmarks hold far more task folders than one run reads. The remote
    side applies the shard again, so the bundle keeps every task before the shard.
    """
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError(f"run id cannot name a folder: {run_id}")
    unsharded = replace(run, shard=None)
    tasks = set()
    for dataset in job.datasets:
        if dataset.is_local():
            selected = unsharded.dataset_tasks(dataset)
            if not selected:
                raise ValueError(f"no task of {dataset.path} is selected; drop it from the job")
            tasks.update(task.resolve() for task in selected)
    tasks.update(
        (run.root / task.path).resolve()
        for task in job.tasks
        if task.path is not None and task.git_url is None
    )
    destination = run.root / ".cache/unity-bundles" / run_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{run_id}-", dir=destination.parent))
    for directory, dirs, names in os.walk(run.root):
        source = Path(directory)
        if source not in tasks and (source / "task.toml").is_file():
            dirs.clear()
            continue
        dirs[:] = [name for name in dirs if name not in UNSTAGED]
        target = staging / source.relative_to(run.root)
        target.mkdir(exist_ok=True)
        # os.walk does not enter linked folders. Link them so the controller rejects them.
        for name in [*names, *(name for name in dirs if (source / name).is_symlink())]:
            os.link(source / name, target / name, follow_symlinks=False)
    shutil.rmtree(destination, ignore_errors=True)
    staging.rename(destination)
    return destination


def runner_request(
    root: Path,
    job_path: Path,
    run_id: str,
    runner: str,
    walltime_seconds: int | None = None,
    *,
    run: EffectiveRun,
) -> ExecutionRequest:
    """Build the request with the runner's own builder when it has one; Unity's otherwise."""
    if runner == "unityhpc":
        return request_for(root, job_path, run_id, walltime_seconds=walltime_seconds, run=run)
    adapter = load_runner(root, runner, run.connection)
    if not hasattr(adapter, "request_for"):
        return request_for(root, job_path, run_id, walltime_seconds=walltime_seconds, run=run)
    if getattr(adapter, "supports_selection", False):
        return adapter.request_for(root, job_path, run_id, walltime_seconds, run=run)
    if run.environment:
        raise ValueError(f"the {runner} runner does not support variants or task selection")
    return adapter.request_for(root, job_path, run_id, walltime_seconds)


SUBMIT_ARGS = Path("results/submit-args.json")


def _stored_path(root: Path, path: Path) -> str:
    path = path.resolve()
    return (path.relative_to(root) if path.is_relative_to(root) else path).as_posix()


@dataclass(frozen=True)
class Submission:
    run: EffectiveRun
    request: ExecutionRequest
    receipt: Path
    arguments: dict

    def record(self) -> None:
        """Publish the receipt before submitting, so uncertain submits can be resumed."""
        self.receipt.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=self.receipt.parent) as staged:
            json.dump(self.arguments, staged, indent=2)
            staged.write("\n")
            staged.flush()
            try:
                self.receipt.hardlink_to(staged.name)
            except FileExistsError:
                if json.loads(self.receipt.read_text()) != self.arguments:
                    raise ValueError(f"submission arguments conflict with {self.receipt}") from None


def submission_for(
    root: Path,
    run_id: str,
    *,
    job: Path | None = None,
    variant: Path | None = None,
    shard: str | None = None,
    task_list: Path | None = None,
    runner_config: Path | None = None,
    walltime_seconds: int | None = None,
    output: Path | None = None,
    runner: str = "unityhpc",
) -> Submission | None:
    """Recover omitted flags from the original submission, if one was recorded."""
    # Validate before using a run ID as a path or glob component.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", run_id):
        raise ValueError("invalid execution identity")
    root = root.resolve()
    receipt = None
    if job is not None:
        receipt = job.resolve().parent / "output" / run_id / SUBMIT_ARGS
    elif output is not None and (output / SUBMIT_ARGS).is_file():
        receipt = output / SUBMIT_ARGS
    else:
        matches = list(root.glob(f"experiments/*/output/{run_id}/{SUBMIT_ARGS}"))
        if len(matches) > 1:
            raise ValueError("multiple submit receipts found for this run ID; pass --job")
        if matches:
            receipt = matches[0]

    supplied = {
        "job": job,
        "variant": variant,
        "shard": shard,
        "task_list": task_list,
        "runner_config": runner_config,
        "walltime_seconds": walltime_seconds,
    }
    if receipt is not None and receipt.is_file():
        saved = json.loads(receipt.read_text())
        if saved.get("runner", "unityhpc") != runner:
            raise ValueError(f"runner conflicts with {receipt}")
        for name, value in supplied.items():
            if isinstance(value, Path):
                path = root / value if name in {"task_list", "runner_config"} else value
                value = _stored_path(root, path)
            if value is not None and value != saved[name]:
                raise ValueError(f"{name} conflicts with {receipt}")
        job = root / saved["job"]
        variant = root / saved["variant"] if saved["variant"] else None
        shard = saved["shard"]
        task_list = Path(saved["task_list"]) if saved["task_list"] else None
        runner_config = root / saved["runner_config"]
        walltime_seconds = saved["walltime_seconds"]
    if job is None:
        if any(value is not None for value in (variant, shard, task_list, walltime_seconds)):
            raise ValueError("fetch requires --job or a submit receipt for run options")
        return None
    run = EffectiveRun.load(
        job,
        variant=variant,
        shard=shard,
        task_list=task_list,
        runner_config=runner_config,
        runner_name=runner,
    )
    request = runner_request(root, job, run_id, runner, walltime_seconds, run=run)
    arguments = {
        "job": _stored_path(root, run.path),
        "variant": _stored_path(root, variant) if variant is not None else None,
        "shard": run.shard,
        "task_list": run.task_list.as_posix() if run.task_list is not None else None,
        "runner_config": _stored_path(root, run.connection),
        "walltime_seconds": request.walltime_seconds,
    }
    if runner != "unityhpc":
        arguments["runner"] = runner
    assert receipt is not None
    return Submission(run, request, receipt, arguments)
