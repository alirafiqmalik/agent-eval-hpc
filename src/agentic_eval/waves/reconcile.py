"""Turn the missing results of a phase's earliest incomplete waves into campaign folders."""

from __future__ import annotations

import re
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

import yaml

from agentic_eval.analysis.collect import mapping
from agentic_eval.jobs import EffectiveRun
from agentic_eval.unity import SUBMIT_ARGS, validate_runner
from agentic_eval.waves.config import WavesConfig, sha256
from agentic_eval.waves.coverage import Coverage, active_phase

RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}")


@dataclass(frozen=True)
class Campaign:
    run_id: str
    phase: str
    gpu: str
    wave: int
    benchmark: str
    methods: tuple[str, ...]
    tasks: tuple[str, ...]
    folder: Path
    command: str
    new: bool


@dataclass(frozen=True)
class Reconciled:
    phase: str | None
    waves: list[int]
    campaigns: list[Campaign]  # highest priority last
    note: str


def method_code(config: WavesConfig, methods: tuple[str, ...]) -> str:
    """'all', or the initials of each method, such as br_tr for basic-rag and telco-rag."""
    if set(methods) == set(config.methods):
        return "all"
    return "_".join(
        "".join(part[0] for part in re.split(r"[-_.]+", method) if part) for method in methods
    )


def split(tasks: list[str], limit: int) -> list[list[str]]:
    """Consecutive parts of near-equal size, none above the limit."""
    count = -(-len(tasks) // limit)
    size, extra = divmod(len(tasks), count)
    parts, start = [], 0
    for index in range(count):
        end = start + size + (index < extra)
        parts.append(tasks[start:end])
        start = end
    return parts


def campaign_id(
    config: WavesConfig, plan: dict, gpu: str, wave: int, bench: str, methods, tasks
) -> str:
    digest = sha256(
        {"tasks": sorted(tasks), "methods": sorted(methods), "gpu": gpu, "plan": plan["sha256"]}
    )[:8]
    code = method_code(config, methods)
    base = f"{config.campaign.prefix}-{gpu}-w{wave}-{bench}-c{wave}-{code}-{digest}"
    run_id, attempt = base, 1
    # A receipt means this exact campaign ran before without these results. Use a new id,
    # because the controller returns the old campaign for an old id.
    while (config.experiment / "output" / run_id / SUBMIT_ARGS).exists():
        attempt += 1
        run_id = f"{base}-r{attempt}"
    if not RUN_ID.fullmatch(run_id):
        raise ValueError(
            f"run id {run_id} is over 101 characters; shorten campaign.prefix or the names"
        )
    return run_id


def compose_variant(config: WavesConfig, bench: str, gpu: str, methods, run_id: str) -> dict:
    """The base variant with the campaign's methods, the GPU's hardware and connection."""
    variant = yaml.safe_load(config.base_variant.read_text())
    if not isinstance(variant, dict):
        raise ValueError(f"{config.base_variant} must be a mapping")
    job = variant.setdefault("job", {})
    runner = variant.setdefault("runner", {})
    if not isinstance(job, dict) or not isinstance(runner, dict):
        raise ValueError(f"{config.base_variant} job and runner sections must be mappings")
    # Keep each agent's other settings, such as kwargs, from the base variant or the job.
    benchmark_job = mapping(yaml.safe_load(config.benchmarks[bench].job.read_text()))
    entries: dict[str, dict] = {}
    for agent in [*(job.get("agents") or []), *(benchmark_job.get("agents") or [])]:
        if isinstance(agent, dict) and isinstance(agent.get("import_path"), str):
            entries.setdefault(agent["import_path"], agent)
    job["job_name"] = run_id
    job["agents"] = [
        {
            **entries.get(config.methods[method], {}),
            "import_path": config.methods[method],
            "model_name": config.model,
        }
        for method in methods
    ]
    runner["hardware"] = dict(config.gpus[gpu].hardware)
    variant["connection"] = config.gpus[gpu].connection.as_posix()
    return variant


def _shown(root: Path, path: Path) -> str:
    path = path.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def submit_command(config: WavesConfig, bench: str, gpu: str, folder: Path, run_id: str) -> str:
    return shlex.join(
        [
            "python",
            "-m",
            "agentic_eval.cli",
            "submit",
            "--runner",
            config.gpus[gpu].runner,
            "--runner-config",
            config.gpus[gpu].connection.as_posix(),
            "--variant",
            _shown(config.root, folder / "variant.yaml"),
            "--task-list",
            _shown(config.root, folder / "tasks.txt"),
            "--walltime-seconds",
            str(config.campaign.walltime_seconds),
            "--run-id",
            run_id,
            _shown(config.root, config.benchmarks[bench].job),
        ]
    )


def _existing(folder: Path, files: dict[str, str]) -> bool:
    """Reuse identical task selections and variant settings without rewriting the files."""
    if not folder.exists():
        return False
    try:
        same = (folder / "tasks.txt").read_text() == files["tasks.txt"] and yaml.safe_load(
            (folder / "variant.yaml").read_text()
        ) == yaml.safe_load(files["variant.yaml"])
    except (OSError, yaml.YAMLError):
        same = False
    if not same:
        raise ValueError(
            f"{folder} exists with other content, so the base variant or GPU settings may have "
            "changed. Campaign folders are never replaced; pass --out with a new folder"
        )
    return True


def _write_folder(config: WavesConfig, bench: str, folder: Path, files: dict[str, str]) -> None:
    folder.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{folder.name}-", dir=folder.parent))
    try:
        for name, text in files.items():
            (staging / name).write_text(text)
        run = EffectiveRun.load(config.benchmarks[bench].job, variant=staging / "variant.yaml")
        validate_runner(run.runner)
        staging.chmod(0o755)
        staging.rename(folder)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def reconcile(
    config: WavesConfig, plan: dict, coverages: list[Coverage], out: Path, waves: int = 1
) -> Reconciled:
    """Write one folder per campaign and return the campaigns, highest priority last.

    Missing results of the first `waves` incomplete waves of the active phase are grouped
    by benchmark, chunk, and the set of methods each task lacks, then split by max_tasks.
    """
    coverage = active_phase(coverages)
    if coverage is None:
        waiting = [
            f"{c.phase.name} waits for {c.phase.after}"
            for c in coverages
            if c.phase.enabled and not c.complete
        ]
        note = (
            f"no phase can start: {'; '.join(waiting)}"
            if waiting
            else "every enabled phase is complete"
        )
        return Reconciled(None, [], [], note)
    phase = coverage.phase
    targets = coverage.incomplete_waves[:waves]
    groups: dict[tuple, list[str]] = {}
    pending = 0
    for chunk in coverage.chunks:
        if chunk.wave in targets:
            pending += sum(chunk.in_flight.values()) + sum(chunk.unknown.values())
            for task in chunk.tasks:
                if methods := chunk.missing.get(task):
                    groups.setdefault((chunk.wave, chunk.benchmark, methods), []).append(task)
    if not groups:
        note = f"phase {phase.name} waves {targets}: nothing missing, {pending} results in flight"
        return Reconciled(phase.name, targets, [], note)
    base = next(iter(config.benchmarks.values()))
    model = EffectiveRun.load(base.job, variant=config.base_variant).agent.get("model")
    if model != config.model:
        raise ValueError(f"{config.base_variant} serves {model}, not the configured {config.model}")

    bench_rank = {name: index for index, name in enumerate(config.benchmarks)}
    method_rank = {name: index for index, name in enumerate(config.methods)}
    drafts = []
    for (wave, bench, methods), tasks in sorted(
        groups.items(),
        key=lambda item: (item[0][0], bench_rank[item[0][1]], [method_rank[m] for m in item[0][2]]),
    ):
        for part in split(tasks, config.campaign.max_tasks):
            run_id = campaign_id(config, plan, phase.run_on, wave, bench, methods, part)
            variant = compose_variant(config, bench, phase.run_on, methods, run_id)
            files = {
                "tasks.txt": "".join(f"{task}\n" for task in sorted(part)),
                "variant.yaml": yaml.safe_dump(variant, sort_keys=False),
            }
            drafts.append((run_id, wave, bench, methods, part, out / run_id, files))
    exists = {draft[0]: _existing(draft[5], draft[6]) for draft in drafts}
    campaigns = []
    for run_id, wave, bench, methods, part, folder, files in drafts:
        if not exists[run_id]:
            _write_folder(config, bench, folder, files)
        command = submit_command(config, bench, phase.run_on, folder, run_id)
        campaigns.append(
            Campaign(
                run_id,
                phase.name,
                phase.run_on,
                wave,
                bench,
                methods,
                tuple(part),
                folder,
                command,
                not exists[run_id],
            )
        )
    # The controller admits the newest campaign first, so the most urgent one goes last.
    campaigns.reverse()
    return Reconciled(phase.name, targets, campaigns, "")
