"""Turn one Harbor job file into a Unity execution request."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import stat
import tarfile
import tomllib
from dataclasses import dataclass, replace
from fnmatch import fnmatch
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import yaml
from harbor.models.job.config import JobConfig

from agentic_eval.jobs import EffectiveRun
from runners.discovery import load_runner, runner_class
from runners.interface import ExecutionRequest

HARDWARE_KEYS = ("id", "gpu_count", "allocated_cpus", "allocated_memory_mb")
GPU_KEYS = ("gpu_name", "gpu_memory_mb")
# Folders the controller never ships. .cache also holds the staged bundles.
UNSTAGED = (".git", ".venv", ".cache")
# A copy of the controller's BASE_EXCLUDES (campaign_contract.py). Keep the two in sync.
CONTROLLER_EXCLUDES = (
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".env",
    ".env.*",
    ".ssh",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "*.pyc",
    "*.pem",
    "*.key",
)
# The controller rejects a bundle whose files hold more bytes than this.
MAX_BUNDLE_BYTES = 256 * 1024 * 1024
# runner.yaml unity_bundle.task_archive ships the selected task folders as this one file.
TASK_ARCHIVE = "harbor-tasks.tar"
BUNDLE_SETTINGS = {"task_archive", "dataset_files", "metadata_key"}


def bundle_settings(runner: dict) -> tuple[bool, dict[str, list[str]], str]:
    """Read runner.yaml unity_bundle: task_archive, dataset_files, and metadata_key.

    Turn it on in a new variant runner overlay or in runner.yaml. Stages hold copies, so
    an edit does not change an earlier stage. With task_archive the node has no task
    folders under the experiment, so keep it off for experiments whose tools read tasks/,
    such as verus_specgym_reproduce.
    """
    settings = runner.get("unity_bundle")
    settings = {} if settings is None else settings
    if type(settings) is not dict or settings.keys() - BUNDLE_SETTINGS:
        raise ValueError(f"runner.yaml unity_bundle may set only {sorted(BUNDLE_SETTINGS)}")
    archive = settings.get("task_archive", False)
    if type(archive) is not bool:
        raise ValueError("unity_bundle.task_archive must be true or false")
    files = settings.get("dataset_files", {})
    if type(files) is not dict or any(
        type(value) is not str
        or type(paths) is not list
        or any(type(path) is not str or not path or Path(path).is_absolute() for path in paths)
        for value, paths in files.items()
    ):
        raise ValueError(
            "unity_bundle.dataset_files must map metadata values to experiment-relative paths"
        )
    key = settings.get("metadata_key", "benchmark")
    if type(key) is not str or not key:
        raise ValueError("unity_bundle.metadata_key must be a nonempty string")
    return archive, files, key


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
    bundle_settings(experiment)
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


def _check_bundle_size(size: int) -> None:
    if size > MAX_BUNDLE_BYTES:
        raise ValueError(
            f"the Unity bundle would hold at least {size:,} bytes, over the controller limit of "
            f"{MAX_BUNDLE_BYTES:,} bytes (256 MiB); select fewer tasks or dataset files"
        )


def stage_bundle(run: EffectiveRun, job: JobConfig, run_id: str) -> Path:
    """Copy the repository into .cache/unity-bundles/<run_id> with only this run's tasks.

    The controller ships every file under the bundle path that it does not exclude, up to
    256 MiB, and the generated benchmarks hold far more task folders than one run reads.
    The remote side applies the shard again, so the bundle keeps every task before the
    shard. The controller creates bundle files one by one on the cluster, so runner.yaml
    unity_bundle.task_archive ships the selected tasks as one tar file instead.
    """
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError(f"run id cannot name a folder: {run_id}")
    archive, dataset_files, metadata_key = bundle_settings(run.runner)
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
    excludes = (*CONTROLLER_EXCLUDES, *runner_class("unityhpc").BUNDLE_EXCLUDES)
    skipped = _unneeded_files(run, job, tasks, dataset_files, metadata_key)
    private = _private_inputs(run, tasks, dataset_files)
    destination = run.root / ".cache/unity-bundles" / run_id
    _check_layout(destination, job, archive)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{run_id}-", dir=destination.parent))
    try:
        size = 0
        for directory, dirs, names in os.walk(run.root):
            source = Path(directory)
            if (source / "task.toml").is_file() and (archive or source not in tasks):
                dirs.clear()
                continue
            relative = source.relative_to(run.root)
            # Skip what the controller excludes anyway; the manifest stays the same.
            dirs[:] = [
                name
                for name in dirs
                if name not in UNSTAGED and not _excluded(relative / name, excludes)
            ]
            names = [
                name
                for name in names
                if not _excluded(relative / name, excludes) and source / name not in skipped
            ]
            if source == run.root / "experiments" and not private:
                dirs[:] = [name for name in dirs if name != "private"]
            if relative.parts[:2] == ("experiments", "private"):
                allowed = private.get(source)
                if allowed is not None:
                    dirs[:] = [name for name in dirs if name in allowed]
                    names = [name for name in names if name in allowed]
            if source == run.root:
                # Only this function writes a task archive. Never ship one from the tree.
                dirs[:] = [name for name in dirs if name != TASK_ARCHIVE]
                names = [name for name in names if name != TASK_ARCHIVE]
            target = staging / relative
            target.mkdir(exist_ok=True)
            # The controller rejects hard links, so copy each file. os.walk does not enter
            # linked folders: keep them and other symlinks as symlinks, which the controller
            # rejects. It skips other special files, so they are not shipped.
            for name in [*names, *(name for name in dirs if (source / name).is_symlink())]:
                info = os.lstat(source / name)
                if stat.S_ISLNK(info.st_mode):
                    os.symlink(os.readlink(source / name), target / name)
                elif stat.S_ISREG(info.st_mode):
                    size += info.st_size
                    _check_bundle_size(size)
                    shutil.copy2(source / name, target / name, follow_symlinks=False)
        if archive:
            size += _write_task_archive(run.root, tasks, staging / TASK_ARCHIVE, excludes)
            _check_bundle_size(size)
        shutil.rmtree(destination, ignore_errors=True)
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def _private_inputs(
    run: EffectiveRun, tasks: set[Path], dataset_files: dict
) -> dict[Path, set[str]]:
    """Prune unrelated private projects before walking their local datasets or results."""
    private = run.root / "experiments/private"
    entries: dict[Path, set[str]] = {}
    experiment = run.path.parent
    inputs = {run.path, experiment / "runner.yaml", experiment / "agent"}
    if run.task_list:
        inputs.add(run.root / run.task_list)
    for paths in dataset_files.values():
        inputs.update(Path(os.path.normpath(experiment / path)) for path in paths)
    for path in inputs | tasks:
        if not path.is_relative_to(private):
            continue
        parts = path.relative_to(private).parts
        if len(parts) < 2:
            raise ValueError("expected a private input inside a project directory")
        entries.setdefault(private, set()).add(parts[0])
        project = private / parts[0]
        entries.setdefault(project, {"resources", "judge"}).add(parts[1])
    return entries


def _excluded(relative: Path, patterns: tuple[str, ...]) -> bool:
    """The controller's rule: a pattern matches the base name or the bundle-relative path."""
    path = relative.as_posix()
    return any(fnmatch(relative.name, pattern) or fnmatch(path, pattern) for pattern in patterns)


def _check_layout(stage: Path, job: JobConfig, archive: bool) -> None:
    """Refuse to replace a stage built with the other task layout.

    Fetch rebuilds the stage and attests it against the submitted manifest, so a layout
    switch would discard the only copy that still matches an in-flight campaign.
    """
    if not stage.is_dir():
        return
    packed = (stage / TASK_ARCHIVE).is_file()
    folders = any(
        (stage / task.path / "task.toml").is_file()
        for task in job.tasks
        if task.path is not None and task.git_url is None and not task.path.is_absolute()
    ) or any(
        (stage / dataset.path).is_dir()
        and any((child / "task.toml").is_file() for child in (stage / dataset.path).iterdir())
        for dataset in job.datasets
        if dataset.is_local() and not dataset.path.is_absolute()
    )
    if (archive and folders and not packed) or (not archive and packed):
        held, wanted = (
            ("task folders", "a task archive") if archive else ("a task archive", "task folders")
        )
        raise ValueError(
            f"{stage} holds {held}, but this run ships {wanted}. Fetch a campaign submitted "
            "with that layout with fetch-staged-unity.py, or remove the stage to rebuild it."
        )


def _unneeded_files(
    run: EffectiveRun, job: JobConfig, tasks: set[Path], dataset_files: dict, key: str
) -> set[Path]:
    """Return the listed dataset files that no selected task needs.

    Each selected task names its dataset in task.toml [metadata]. A task without a listed
    value, or a task that cannot be read here, ships every listed file. Files that
    dataset_files does not list always ship.
    """
    if not dataset_files:
        return set()
    experiment = run.path.parent
    listed = {}
    for value, paths in dataset_files.items():
        listed[value] = {Path(os.path.normpath(experiment / path)) for path in paths}
        if outside := [path for path in listed[value] if not path.is_relative_to(run.root)]:
            raise ValueError(
                f"unity_bundle.dataset_files path is outside the repository: {outside[0]}"
            )
    every = set().union(*listed.values())
    needed = every
    if tasks and all(d.is_local() for d in job.datasets) and not any(t.git_url for t in job.tasks):
        values = set()
        for task in tasks:
            metadata = tomllib.loads((task / "task.toml").read_text()).get("metadata")
            value = metadata.get(key) if isinstance(metadata, dict) else None
            values.add(value if isinstance(value, str) else None)
        if all(value in listed for value in values):
            needed = set().union(*(listed[value] for value in values))
    if missing := sorted(path for path in needed if not path.is_file()):
        names = ", ".join(path.relative_to(run.root).as_posix() for path in missing)
        raise ValueError(f"unity_bundle.dataset_files names missing files: {names}")
    return every - needed


def _write_task_archive(
    root: Path, tasks: set[Path], destination: Path, excludes: tuple[str, ...]
) -> int:
    """Pack the selected task folders into one byte-stable tar and return its size.

    Like the controller's own tar, it holds files only, with the controller's exclusions
    and modes. Members are sorted by path with fixed headers, so a rebuild from the same
    tree gives the same bytes and fetch can attest it.
    """
    files = []
    for task in tasks:
        if not task.is_relative_to(root):
            raise ValueError(f"selected task is outside the repository: {task}")
        relative = task.relative_to(root)
        if any(_excluded(part, excludes) for part in (relative, *relative.parents[:-1])):
            raise ValueError(f"selected task is excluded from the Unity bundle: {relative}")
        for directory, dirs, names in os.walk(task):
            source = Path(directory)
            dirs[:] = [n for n in dirs if not _excluded((source / n).relative_to(root), excludes)]
            shipped = [n for n in names if not _excluded((source / n).relative_to(root), excludes)]
            for name in [*dirs, *shipped]:
                path = source / name
                mode = path.lstat().st_mode
                # Stricter than the controller, which skips special files: a task in the
                # archive must hold exactly the files it held as a folder.
                if stat.S_ISLNK(mode) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                    raise ValueError(
                        "task archives hold only regular files and folders: "
                        f"{path.relative_to(root).as_posix()}"
                    )
                if stat.S_ISREG(mode):
                    files.append((path.relative_to(root).as_posix(), path, mode & 0o777))
    with (
        destination.open("xb") as stream,
        tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as packed,
    ):
        for name, path, mode in sorted(files):
            data = path.read_bytes()
            # TarInfo defaults to mtime 0, uid and gid 0, and empty owner names.
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            packed.addfile(info, io.BytesIO(data))
    destination.chmod(0o644)
    return destination.stat().st_size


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
