"""Start one Harbor job and collect its logs into the experiment output."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, mkdtemp

import yaml
from harbor.models.job.config import JobConfig

from agentic_eval.jobs import CONFIG_ENV, EffectiveRun


def _agent(experiment: Path, config: dict | None) -> dict:
    if config is None:
        config = (
            json.loads(os.environ["EVAL_AGENT_CONFIG"])
            if os.environ.get("EVAL_AGENT_CONFIG")
            else yaml.safe_load((experiment / "agent/agent-config.yaml").read_text())
        )
    if type(config) is not dict or not isinstance(config.get("model"), str) or not config["model"]:
        raise ValueError("agent-config.yaml requires a model id")
    return config


def harbor_command(
    job: Path,
    jobs_dir: Path,
    base_url: str | None,
    *,
    experiment: Path | None = None,
    agent_config: dict | None = None,
) -> list[str]:
    """Build the Harbor invocation for this experiment."""
    harbor = shutil.which("harbor")
    if harbor is None:
        raise ValueError("harbor is not installed")
    experiment = experiment or job.resolve().parent
    agent = _agent(experiment, agent_config)
    prompt = experiment / "agent/prompts/system.md"
    if not prompt.is_file():
        raise ValueError(f"missing system prompt: {prompt}")
    job_config = yaml.safe_load(job.read_text())
    environment_config = job_config.get("environment", {})
    environment = environment_config.get("import_path") or "singularity"
    command = [harbor, "run", "--config", str(job), "--env", environment]
    if environment_config.get("type", "singularity") == "singularity":
        # Singularity shares the host network; give it the host's resolver.
        resolver = {
            "type": "bind",
            "source": "/etc/resolv.conf",
            "target": "/etc/resolv.conf",
            "read_only": True,
        }
        command.extend(["--mounts", json.dumps([resolver])])
    command += [
        "--jobs-dir",
        str(jobs_dir),
        "--extra-instruction-path",
        str(prompt),
        "--quiet",
        "--yes",
    ]
    if version := agent.get("version"):
        command.extend(["--ak", f"version={version}"])
    if max_output_tokens := agent.get("max_output_tokens"):
        command.extend(["--ae", f"QWEN_CODE_MAX_OUTPUT_TOKENS={max_output_tokens}"])
    if (
        base_url
        and job_config.get("agents")
        and all(a.get("name") == "qwen-coder" for a in job_config["agents"])
    ):
        # Harbor reads the allocation's private OPENAI_API_KEY from its
        # environment. An explicit key here would override that credential.
        command.extend(["--ak", f"base_url={base_url}"])
    return command


def post_run(experiment: Path, run_dir: Path) -> None:
    """Write the combined trajectory and the score summary for one run."""
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    scripts = (
        experiment / "tools/trajectory/export.py",
        experiment / "tools/eval/summarize.py",
    )
    export, summarize = scripts
    if subprocess.call([sys.executable, str(export), str(logs)]) != 0:
        raise ValueError(f"trajectory export failed: {export}")
    if subprocess.call([sys.executable, str(summarize), str(run_dir)]) != 0:
        raise ValueError(f"result summary failed: {summarize}")


def _patch_image(destination: Path, image: Path) -> None:
    for task_file in destination.rglob("task.toml"):
        patched, count = re.subn(
            r'(?m)^docker_image\s*=\s*"[^"]+\.sif"[ \t]*$',
            lambda _: f'docker_image = "{image.resolve()}"',
            task_file.read_text(),
        )
        if count != 1:
            raise ValueError(f"expected one sandbox image in {task_file}")
        task_file.chmod(task_file.stat().st_mode | stat.S_IWUSR)
        task_file.write_text(patched)


def _owner_writable(root: Path) -> None:
    """Let the owner remove a copy of a read-only source tree."""
    for directory, _, names in os.walk(root):
        for path in (Path(directory), *(Path(directory) / name for name in names)):
            mode = path.lstat().st_mode
            if not stat.S_ISLNK(mode) and not mode & stat.S_IWUSR:
                path.chmod(stat.S_IMODE(mode) | stat.S_IWUSR)


def unpack_tasks(run: EffectiveRun, archive: Path, destination: Path) -> EffectiveRun:
    """Unpack only the tasks this run selects from a Unity task archive.

    The archive holds the tasks selected before the shard. Each dataset selects from the
    names under its own path, as it would from the bundle's task folders, so only this
    node's tasks reach the disk.
    """
    job = JobConfig.model_validate(copy.deepcopy(run.job))
    with tarfile.open(archive) as tasks:
        members = tasks.getmembers()
        archived = {}
        for member in members:
            path = PurePosixPath(member.name)
            if path.name == "task.toml":
                archived.setdefault(path.parent.parent.as_posix(), set()).add(path.parent.name)
        run = replace(
            run,
            task_root=destination,
            archived_tasks={base: tuple(sorted(names)) for base, names in archived.items()},
        )
        selected = [
            run.task_path(task.path)
            for task in job.tasks
            if task.path is not None and task.git_url is None
        ]
        for dataset in job.datasets:
            if dataset.is_local():
                selected.extend(run.dataset_tasks(dataset))
        wanted = {PurePosixPath(task.relative_to(destination).as_posix()) for task in selected}
        destination.mkdir(parents=True, exist_ok=True)
        # The data filter keeps content and the owner's exec bit, but sets owner read and
        # write and drops group/other write. Task folders do not keep exact modes either:
        # the controller extracts them under umask 077.
        tasks.extractall(
            destination,
            [
                member
                for member in members
                if not wanted.isdisjoint(PurePosixPath(member.name).parents)
            ],
            filter="data",
        )
    return run


def stage_job(
    job: Path, staging_dir: Path, image: Path | None = None, *, run: EffectiveRun | None = None
) -> Path:
    """Materialize the selected tasks and optionally point them at the allocation image."""
    run = run or EffectiveRun.load(job)
    config = copy.deepcopy(run.job)
    harbor_job = JobConfig.model_validate(config)
    if run.has_selection and (
        harbor_job.tasks or any(not d.is_local() for d in harbor_job.datasets)
    ):
        raise ValueError("shard and task list require a job with only local datasets")
    datasets = []
    for index, (item, dataset) in enumerate(
        zip(config.get("datasets", []), harbor_job.datasets, strict=True)
    ):
        if not dataset.is_local():
            if "task_names" in item:
                raise ValueError("cannot stage task_names for a remote dataset")
            datasets.append(item)
            continue
        selected = run.dataset_tasks(dataset)
        if not selected:
            continue
        destination = staging_dir / f"datasets-{index}"
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True)
        for task in selected:
            shutil.copytree(task, destination / task.name)
            _owner_writable(destination / task.name)
        if image is not None:
            _patch_image(destination, image)
        item["path"] = str(destination.resolve())
        for applied in ("task_names", "exclude_task_names", "n_tasks"):
            item.pop(applied, None)
        datasets.append(item)
    if harbor_job.datasets and not datasets and not harbor_job.tasks:
        raise ValueError("task selection is empty across all datasets")
    if "datasets" in config:
        config["datasets"] = datasets
    # Tasks under task_root are absent from the source tree, so stage them even without an image.
    if image is not None or run.task_root is not None:
        for index, (item, task) in enumerate(
            zip(config.get("tasks", []), harbor_job.tasks, strict=True)
        ):
            if task.path is None or task.git_url is not None:
                continue
            destination = staging_dir / f"tasks-{index}"
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(run.task_path(task.path), destination)
            _owner_writable(destination)
            if image is not None:
                _patch_image(destination, image)
            item["path"] = str(destination.resolve())
    for agent in config.get("agents", []):
        if (agent.get("model_name") or "").startswith("hosted_vllm/"):
            # Harbor resolves the allocation credential at execution time.
            agent.setdefault("env", {}).setdefault("HOSTED_VLLM_API_KEY", "${OPENAI_API_KEY}")
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_job = staging_dir / "job.yaml"
    staged_job.write_text(yaml.safe_dump(config, sort_keys=False))
    return staged_job


def run_job(
    job: Path,
    jobs_dir: Path,
    base_url: str | None = None,
    image: Path | None = None,
    *,
    staging_dir: Path | None = None,
    task_archive: Path | None = None,
    run: EffectiveRun | None = None,
) -> int:
    """Validate the job, run Harbor, then write logs and results.

    task_archive names a Unity bundle's task archive. Its selected tasks are unpacked,
    staged, and then removed again.
    """
    run = run or EffectiveRun.load(job)
    unpacked = None
    try:
        if task_archive is not None:
            jobs_dir.mkdir(parents=True, exist_ok=True)
            if staging_dir is not None:
                unpacked = staging_dir / "archive"
                shutil.rmtree(unpacked, ignore_errors=True)
            else:
                # Without node-local scratch, unpack beside the job output.
                unpacked = Path(mkdtemp(prefix="task-archive-", dir=jobs_dir.parent))
            run = unpack_tasks(run, task_archive, unpacked)
        run.validated_job()
        job = run.path
        jobs_dir.mkdir(parents=True, exist_ok=True)
        if (
            staging_dir is not None
            or image is not None
            or run.has_selection
            or run.environment.keys() & CONFIG_ENV.values()
            or run.task_root is not None
        ):
            job = stage_job(
                job, staging_dir or jobs_dir.parent / "staged", image, run=run
            ).resolve()
    finally:
        if unpacked is not None:
            shutil.rmtree(unpacked, ignore_errors=True)
    experiment = run.path.parent
    env = {**os.environ, **run.environment}
    pythonpath = [str(run.root / "src"), str(experiment / "tools")]
    pythonpath.extend(env.get("PYTHONPATH", "").split(os.pathsep))
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(filter(None, pythonpath)))
    if base_url:
        env["OPENAI_BASE_URL"] = base_url
    status = subprocess.call(
        harbor_command(job, jobs_dir, base_url, experiment=experiment, agent_config=run.agent),
        cwd=run.root,
        env=env,
    )
    post_run(experiment, jobs_dir.parent)
    return status


def main(argv: list[str] | None = None) -> int:
    """Entry point for the cluster script: `python -m agentic_eval.launch`."""
    parser = argparse.ArgumentParser(description="Run one Harbor job into a logs directory")
    parser.add_argument("job", type=Path)
    parser.add_argument("--jobs-dir", type=Path, required=True)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--task-archive", type=Path)
    args = parser.parse_args(argv)
    return run_job(
        args.job,
        args.jobs_dir,
        args.base_url,
        args.image,
        staging_dir=args.staging_dir,
        task_archive=args.task_archive,
    )


def unpack_run(destination: Path) -> None:
    """Extract a fetched Harbor archive into the run directory."""
    for archive in sorted(destination.rglob("harbor-jobs.tar.gz")):
        with tarfile.open(archive) as bundle:
            bundle.extractall(destination, filter="data")


def write_evaluation_manifest(
    output: Path,
    run_id: str,
    job: Path | None,
    campaign: dict,
    receipts: list[dict],
    *,
    summary: dict | None = None,
    unpacked: bool = False,
) -> tuple[Path, dict]:
    hardware_paths = list(output.glob("*/.controller/hardware-*.json"))
    hardware_verified = bool(hardware_paths) and all(
        json.loads(path.read_text()).get("verified") is True for path in hardware_paths
    )
    tasks = campaign.get("tasks", [])
    complete = None
    if summary is not None:
        complete = (
            campaign.get("state") == "completed"
            and bool(tasks)
            and all(task.get("state") == "completed" for task in tasks)
            and hardware_verified
            and summary.get("complete") is True
            and isinstance(summary.get("expected_total"), int)
            and summary["expected_total"] > 0
            and summary.get("expected_total") == summary.get("total")
        )
    manifest = {
        "run_id": run_id,
        "job": str(job.resolve()) if job is not None else None,
        "campaign_state": campaign.get("state"),
        "source_sha256": campaign.get("spec", {}).get("bundle_manifest", {}).get("sha256"),
        "request_sha256": campaign.get("request_hash"),
        "slurm_job_ids": [task.get("job_id") for task in tasks],
        "hardware_verified": hardware_verified,
        "artifacts": receipts,
        "unpacked": unpacked or summary is not None,
        "summary": {
            key: (summary or {}).get(key) for key in ("passed", "total", "expected_total", "errors")
        },
        "complete": complete,
    }
    path = output / "results/evaluation-manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with suppress(FileNotFoundError, json.JSONDecodeError):
        previous = json.loads(path.read_text())
        if isinstance(previous, dict):
            timestamp = previous.pop("collected_at", None)
            derived = {"unpacked", "summary", "complete"}
            if summary is None and (
                {key: value for key, value in previous.items() if key not in derived}
                == {key: value for key, value in manifest.items() if key not in derived}
            ):
                manifest.update({key: previous[key] for key in derived if key in previous})
                manifest["unpacked"] |= unpacked
            if timestamp is not None and previous == manifest:
                return path, manifest | {"collected_at": timestamp}
    manifest["collected_at"] = datetime.now(UTC).isoformat()
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as staged:
        json.dump(manifest, staged, indent=2)
        staged.write("\n")
    Path(staged.name).replace(path)
    return path, manifest


if __name__ == "__main__":
    raise SystemExit(main())
