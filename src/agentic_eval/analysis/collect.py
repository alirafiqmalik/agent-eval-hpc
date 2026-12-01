import csv
import json
import math
import tarfile
import tomllib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from .rows import PHASES, Allocation, CallRow, Collection, GpuSample, Scalar, TrialRow
from .vllm import SNAPSHOTS, metric_deltas, summarize_metrics

type TrialFiles = dict[str, bytes]

RUN_FILES = (
    "result.json",
    "lock.json",
    "agent/trajectory.json",
    "agent/answer.json",
    "agent/diagnostics.json",
    "agent/rag_trace.json",
    "verifier/details.json",
    "task/task.toml",
    "task.toml",
)


def iter_run_trials(run: Path, *, from_archive: bool = False) -> Iterator[tuple[Path, TrialFiles]]:
    """Yield result directories and their selected files, including job-level results."""
    for directory, files in iter_run_artifacts(run, from_archive=from_archive):
        if "result.json" in files:
            yield directory, files


def iter_run_artifacts(
    run: Path, *, from_archive: bool = False
) -> Iterator[tuple[Path, TrialFiles]]:
    logs = run / "logs"
    if logs.is_dir() and not from_archive:
        for result in sorted(logs.rglob("result.json")):
            files = {}
            for name in RUN_FILES:
                try:
                    files[name] = (result.parent / name).read_bytes()
                except OSError:
                    continue
            yield result.parent, files
        snapshots = {}
        for name in SNAPSHOTS:
            path = run / name
            if path.is_file():
                snapshots[path.name] = path.read_bytes()
        if snapshots:
            yield logs / "vllm-metrics", snapshots
        return

    archives = sorted(run.rglob("harbor-jobs.tar.gz"))
    if not archives:
        raise ValueError(f"Run has no logs directory or Harbor archive: {run}")
    # Tar order can interleave files from different trials. Group by directory before
    # yielding in the same order as the on-disk result paths.
    directories: dict[Path, TrialFiles] = {}
    suffixes = [(name, Path(name).parts) for name in RUN_FILES]
    basenames = {parts[-1] for _, parts in suffixes} | {"start.prom", "end.prom"}
    for archive in archives:
        snapshots = {}
        with tarfile.open(archive, "r|gz") as bundle:
            for member in bundle:
                path = Path(member.name)
                if (
                    not member.isfile()
                    or path.name not in basenames
                    or path.parts[:1] != ("logs",)
                    or ".." in path.parts
                ):
                    continue
                if path.as_posix() in SNAPSHOTS:
                    stream = bundle.extractfile(member)
                    assert stream is not None
                    with stream:
                        snapshots[path.name] = stream.read()
                    continue
                for name, suffix in suffixes:
                    if len(path.parts) > len(suffix) and path.parts[-len(suffix) :] == suffix:
                        directory = run.joinpath(*path.parts[: -len(suffix)])
                        stream = bundle.extractfile(member)
                        assert stream is not None
                        with stream:
                            directories.setdefault(directory, {})[name] = stream.read()
                        break
        if snapshots:
            yield archive / "logs/vllm-metrics", snapshots
    for directory in sorted(directories):
        files = directories.pop(directory)
        if "result.json" in files:
            yield directory, files


def mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def read_object(source: Path | bytes) -> dict:
    try:
        return mapping(json.loads(source.read_bytes() if isinstance(source, Path) else source))
    except (OSError, ValueError):
        return {}


def number(value) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        parsed = float(value)
    except OverflowError:
        return None
    return parsed if math.isfinite(parsed) else None


def string(value) -> str | None:
    return value if isinstance(value, str) and value else None


def integer(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def timestamp(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def seconds(interval: dict) -> float | None:
    start, end = (timestamp(interval.get(key)) for key in ("started_at", "finished_at"))
    return (end - start).total_seconds() if start and end and end >= start else None


def flatten(obj: dict, prefix: str) -> dict[str, Scalar]:
    result = {}
    for key, value in obj.items():
        name = f"{prefix}.{key}"
        if isinstance(value, dict):
            result.update(flatten(value, name))
        elif value is None or isinstance(value, (str, bool)) or number(value) is not None:
            result[name] = value
    return result


def call_rows(steps: list, key: str, model: str | None) -> list[CallRow]:
    calls = []
    for step in steps:
        step = mapping(step)
        metrics = mapping(step.get("metrics"))
        if step.get("source", "agent") != "agent" or not metrics:
            continue
        extra = mapping(step.get("extra")) | mapping(metrics.get("extra"))
        calls.append(
            CallRow(
                key,
                integer(step.get("step_id")),
                string(step.get("model")) or model,
                integer(metrics.get("prompt_tokens")),
                integer(metrics.get("completion_tokens")),
                integer(metrics.get("cached_tokens")),
                integer(
                    metrics.get(
                        "reasoning_tokens",
                        extra.get("reasoning_tokens", extra.get("thoughts_tokens")),
                    )
                ),
                number(extra.get("latency_s")),
                number(extra.get("ttft_s")),
                string(extra.get("kind")),
                string(extra.get("finish_reason")),
            )
        )
    return calls


def usage(agent_result: dict, final: dict, calls: list[CallRow]) -> dict:
    fields = {
        "input_tokens": "prompt_tokens",
        "output_tokens": "completion_tokens",
        "cache_tokens": "cached_tokens",
    }
    totals = {}
    for harbor, atif in fields.items():
        native = integer(agent_result.get(f"n_{harbor}"))
        reported = integer(final.get(f"total_{atif}"))
        if reported is None:
            values = [getattr(call, atif) for call in calls]
            if values and all(value is not None for value in values):
                reported = sum(values)
        totals[harbor] = native if native else reported
    return totals


def task_metadata(files: TrialFiles) -> dict:
    for name in ("task.toml", "task/task.toml"):
        if name in files:
            try:
                return mapping(tomllib.loads(files[name].decode()).get("metadata"))
            except ValueError:
                continue
    return {}


def read_trial(
    run: Path, directory: Path, files: TrialFiles, result: dict
) -> tuple[TrialRow, list[CallRow]]:
    config = mapping(result.get("config"))
    configured_agent = mapping(config.get("agent"))
    configured_task = mapping(config.get("task"))
    agent = mapping(result.get("agent_info"))
    agent_result = mapping(result.get("agent_result"))
    model = string(configured_agent.get("model_name")) or string(
        mapping(agent.get("model_info")).get("name")
    )
    trajectory = read_object(files.get("agent/trajectory.json", b""))
    steps = trajectory.get("steps")
    key = str(directory)
    calls = call_rows(steps, key, model) if isinstance(steps, list) else []
    final = mapping(trajectory.get("final_metrics"))
    details = task_metadata(files) | read_object(files.get("verifier/details.json", b""))
    rewards = {
        key: parsed
        for key, value in mapping(mapping(result.get("verifier_result")).get("rewards")).items()
        if (parsed := number(value)) is not None
    }
    dataset = string(result.get("source")) or string(configured_task.get("source"))
    namespace = string(details.get("benchmark")) or dataset
    task = result["task_name"]
    job_path = directory.parent
    return TrialRow(
        trial_key=key,
        run_dir=str(run),
        job_name=job_path.name if job_path != run / "logs" else run.name,
        trial_name=result["trial_name"],
        task_name=task,
        agent=string(agent.get("name"))
        or string(configured_agent.get("name"))
        or string(configured_agent.get("import_path")),
        model=model,
        dataset=dataset,
        item=f"{namespace}/{task}" if namespace else task,
        attempt=integer(config.get("attempt", result.get("attempt"))),
        rewards=rewards,
        score=rewards.get("reward"),
        scored=bool(rewards),
        exception_type=string(mapping(result.get("exception_info")).get("exception_type")),
        **{f"{phase}_s": seconds(mapping(result.get(phase))) for phase in PHASES[:-1]},
        total_s=seconds(result),
        started_at=string(result.get("started_at")),
        finished_at=string(result.get("finished_at")),
        **usage(agent_result, final, calls),
        n_steps=len(steps) if isinstance(steps, list) else integer(final.get("total_steps")),
        n_llm_calls=integer(
            final.get("total_llm_calls", mapping(final.get("extra")).get("total_llm_calls"))
        ),
        cost_usd=number(agent_result.get("cost_usd"))
        if agent_result.get("cost_usd") is not None
        else number(final.get("total_cost_usd")),
        extras=flatten(details, "detail") | flatten(mapping(agent_result.get("metadata")), "meta"),
    ), calls


def sample_number(value: str | None) -> float | None:
    try:
        return number(float((value or "").split()[0]))
    except (ValueError, IndexError):
        return None


def read_gpu(run: Path, data: Collection) -> None:
    for directory in sorted(run.rglob(".controller")):
        receipts = {p.stem.removeprefix("hardware-"): p for p in directory.glob("hardware-*.json")}
        samples = {
            p.stem.removeprefix("gpu-samples-"): p for p in directory.glob("gpu-samples-*.csv")
        }
        for suffix in sorted(receipts.keys() | samples.keys()):
            receipt = read_object(receipts[suffix]) if suffix in receipts else {}
            job_id = str(receipt["job_id"]) if receipt.get("job_id") is not None else None
            allocation = f"{directory}/{job_id or 'allocation'}-{suffix}"
            gpus = receipt.get("gpus")
            first = mapping(gpus[0]) if isinstance(gpus, list) and gpus else {}
            data.allocations.append(
                Allocation(
                    allocation,
                    str(run),
                    job_id,
                    integer(receipt.get("attempt")),
                    receipt.get("node"),
                    len(gpus) if isinstance(gpus, list) else None,
                    receipt.get("verified"),
                    string(first.get("name")),
                    integer(first.get("memory_mb")),
                )
            )
            if suffix not in samples:
                continue
            with samples[suffix].open(newline="") as stream:
                for row in csv.DictReader(stream, skipinitialspace=True):
                    time = (row.get("timestamp") or "").strip().replace("/", "-")
                    index = sample_number(row.get("index"))
                    if timestamp(time) is None or index is None or not index.is_integer():
                        continue
                    data.gpu_samples.append(
                        GpuSample(
                            allocation,
                            time,
                            int(index),
                            sample_number(row.get("utilization.gpu [%]")),
                            sample_number(row.get("memory.used [MiB]")),
                            sample_number(row.get("power.draw [W]")),
                        )
                    )


def collect(runs: list[Path], *, from_archive: bool = False) -> Collection:
    data = Collection()
    for run in dict.fromkeys(path.resolve() for path in runs):
        metrics = []
        for directory, files in iter_run_artifacts(run, from_archive=from_archive):
            if "result.json" not in files:
                metrics.append(metric_deltas(files))
                continue
            result = read_object(files.get("result.json", b""))
            if isinstance(result.get("stats"), dict) and "trial_name" not in result:
                data.job_results += 1
            elif all(isinstance(result.get(key), str) for key in ("task_name", "trial_name")):
                trial, calls = read_trial(run, directory, files, result)
                data.trials.append(trial)
                data.calls.extend(calls)
            else:
                data.malformed_results += 1
        if metrics:
            data.vllm_metrics.append({"run_dir": str(run), **summarize_metrics(metrics)})
        read_gpu(run, data)
    return data
