"""Index every fetched trial with the GPU that produced it, one JSONL shard per run."""

from __future__ import annotations

import json
import os
import re
import tarfile
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from agentic_eval.analysis.collect import (
    integer,
    iter_run_trials,
    mapping,
    read_gpu,
    read_object,
    read_trial,
    string,
)
from agentic_eval.analysis.rows import Allocation, Collection
from agentic_eval.unity import SUBMIT_ARGS
from agentic_eval.waves.config import RunFilter, normal

INDEX_VERSION = 3
ARCHIVE = "harbor-jobs.tar.gz"
MANIFEST = Path("results/evaluation-manifest.json")
FINGERPRINTS = ("snapshot_sha256", "template_sha256", "final_prompt_sha256", "truncated_passages")
SCAN_ERRORS = (OSError, EOFError, tarfile.TarError, zlib.error, ValueError, KeyError, TypeError)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def replace_file(path: Path, text: str) -> None:
    """Replace a file in one step, so readers never see half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}-", delete=False) as staged:
        staged.write(text)
    Path(staged.name).replace(path)


def hardware_files(run: Path) -> list[Path]:
    return sorted(
        path for folder in run.rglob(".controller") for path in folder.glob("hardware-*.json")
    )


def run_allocation(run: Path) -> Allocation | None:
    """The hardware record of the attempt that wrote the archive.

    That is the record of a Slurm job that the fetch manifest names, else the highest attempt.
    When that record names no GPU, the GPU stays unknown: an older attempt is never used.
    """
    jobs = read_object(run / MANIFEST).get("slurm_job_ids")
    jobs = {str(job) for job in jobs if job is not None} if isinstance(jobs, list) else set()
    records = []
    for path in hardware_files(run):
        record = read_object(path)
        suffix = path.stem.removeprefix("hardware-")
        attempt = integer(record.get("attempt"))
        if attempt is None:
            attempt = int(suffix) if suffix.isdigit() else -1
        job_id = str(record["job_id"]) if record.get("job_id") is not None else None
        # read_gpu names the allocation of each record this way.
        name = f"{path.parent}/{job_id or 'allocation'}-{suffix}"
        records.append((job_id in jobs, attempt, name))
    if not records:
        return None
    wanted = max(records)[2]
    data = Collection()
    read_gpu(run, data)
    return next((item for item in data.allocations if item.allocation_id == wanted), None)


def run_backend(receipt: dict, run_id: str) -> str | None:
    runner = f"{receipt.get('runner') or ''} {receipt.get('runner_config') or ''}"
    if "modal" in runner:
        return "modal"
    if "unityhpc" in runner:
        return "unity"
    return next((name for name in ("modal", "unity") if name in run_id), None)


class Datasets:
    """Find the dataset folder of a trial from its staged source name and the run's job."""

    def __init__(self, root: Path):
        self.root = root
        self.listings: dict[str, set[str]] = {}

    def has(self, dataset: str, task: str) -> bool:
        if dataset not in self.listings:
            try:
                self.listings[dataset] = set(os.listdir(self.root / dataset))
            except OSError:
                self.listings[dataset] = set()
        return task in self.listings[dataset]

    def of_run(self, receipt: dict) -> list[str | None]:
        """The effective job's dataset paths, in the order the staged names count them."""
        try:
            datasets = yaml.safe_load((self.root / receipt["job"]).read_text()).get("datasets")
            if receipt.get("variant"):
                overlay = mapping(yaml.safe_load((self.root / receipt["variant"]).read_text()))
                datasets = mapping(overlay.get("job")).get("datasets", datasets)
        except (OSError, KeyError, TypeError, AttributeError, yaml.YAMLError):
            return []
        return [
            normal(item["path"]) if isinstance(item, dict) and string(item.get("path")) else None
            for item in datasets or []
        ]

    def find(self, datasets: list[str | None], result: dict, task: str) -> str | None:
        configured = mapping(mapping(result.get("config")).get("task"))
        source = string(result.get("source")) or string(configured.get("source")) or ""
        path = Path(string(configured.get("path")) or ".")
        candidates = []
        if match := re.fullmatch(r"datasets-([0-9]+)", source):
            # Staged runs name the job's datasets by position.
            if int(match[1]) < len(datasets):
                candidates.append(datasets[int(match[1])])
        elif path.is_absolute() and path.is_relative_to(self.root):
            candidates.append(path.parent.relative_to(self.root).as_posix())
        candidates += datasets
        return next((item for item in candidates if item and self.has(item, task)), None)


def scan_run(run: Path, root: Path, datasets: Datasets | None = None) -> list[dict]:
    """One row per trial in the run's Harbor archives."""
    datasets = datasets or Datasets(root)
    receipt = read_object(run / SUBMIT_ARGS)
    job_datasets = datasets.of_run(receipt) if receipt else []
    allocation = run_allocation(run)
    backend = run_backend(receipt, run.name)
    rows = []
    for directory, files in iter_run_trials(run, from_archive=True):
        result = read_object(files["result.json"])
        if not all(isinstance(result.get(key), str) for key in ("task_name", "trial_name")):
            continue
        trial, calls = read_trial(run, directory, files, result)
        metrics = read_object(files.get("verifier/details.json", b"")).get("metrics")
        usage = None
        if "agent/trajectory.json" in files:
            usage = {}
            for name in ("prompt_tokens", "completion_tokens"):
                values = [value for call in calls if (value := getattr(call, name)) is not None]
                usage[name] = sum(values) if values else None
        fingerprints = None
        if "agent/rag_trace.json" in files:
            trace = read_object(files["agent/rag_trace.json"])
            fingerprints = {key: trace[key] for key in FINGERPRINTS if key in trace}
        rows.append(
            {
                "run_id": run.name,
                "backend": backend,
                "gpu_name": allocation.gpu_name if allocation else None,
                "gpu_memory_mb": allocation.gpu_memory_mb if allocation else None,
                "node": allocation.node if allocation else None,
                "attempt": allocation.attempt if allocation else None,
                "verified": allocation.verified if allocation else None,
                "benchmark": datasets.find(job_datasets, result, trial.task_name),
                "task": trial.task_name,
                "trial": trial.trial_name,
                "method": trial.agent,
                "import_path": string(
                    mapping(mapping(result.get("config")).get("agent")).get("import_path")
                ),
                "model": trial.model,
                "scored": isinstance(metrics, dict),
                "started_at": trial.started_at,
                "finished_at": trial.finished_at,
                "metrics": metrics if isinstance(metrics, dict) else None,
                "usage": usage,
                "fingerprints": fingerprints,
                "exception_type": trial.exception_type,
            }
        )
    return rows


def archive_key(run: Path, archives: list[Path]) -> list:
    """Path, size, and mtime of the run's archives and hardware records."""
    files = archives + hardware_files(run)
    key = []
    for path in files:
        stat = path.stat()
        key.append([path.relative_to(run).as_posix(), stat.st_size, stat.st_mtime_ns])
    return key


@dataclass
class IndexReport:
    runs: int = 0
    scanned: list[str] = field(default_factory=list)
    unchanged: int = 0
    missing: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    # Rows that a rescan kept because the new archive lacks them, per run.
    superseded: dict[str, int] = field(default_factory=dict)
    # Runs in the manifest whose shard file is gone, with their rows.
    lost: list[str] = field(default_factory=list)
    # The archive key whose rows the index holds, per run read in this pass.
    keys: dict[str, list] = field(default_factory=dict)


def _manifest(path: Path) -> dict:
    """The index manifest. One that exists but cannot be read stops the update."""
    if not path.exists():
        return {}
    try:
        manifest = json.loads(path.read_text())
        if not isinstance(manifest, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {path}: {exc}; move it away to rebuild it") from None
    return manifest


def _shard_rows(shard: Path) -> Iterator[dict]:
    with shard.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(
                    f"cannot read {shard}:{number}: {exc}; "
                    "move this shard away and run waves index again"
                ) from None
            yield row


def _merge(shard: Path, rows: list[dict], key) -> tuple[list[dict], int]:
    """The new rows, plus the rows of earlier archives that the new archive lacks.

    A kept row is marked superseded, with the key of the archive it came from.
    """
    if not shard.is_file():
        return rows, 0
    trials = {row["trial"] for row in rows}
    kept, added = [], 0
    for row in _shard_rows(shard):
        if row.get("trial") in trials:
            continue
        if not row.get("superseded"):
            row.update(superseded=True, archive_key=key)
            added += 1
        kept.append(row)
    return rows + kept, added


def _write_manifest(path: Path, entries: dict) -> None:
    replace_file(path, json.dumps({"version": INDEX_VERSION, "runs": entries}, indent=1) + "\n")


def update_index(experiment: Path, root: Path, index: Path) -> IndexReport:
    """Scan new or changed runs. No row is dropped: rows of runs whose archives vanished
    stay, and a rescan keeps the rows that the new archive lacks."""
    path = index / "manifest.json"
    shards = index / "runs"
    manifest = _manifest(path)
    entries = {run: mapping(entry) for run, entry in mapping(manifest.get("runs")).items()}
    if manifest.get("version") != INDEX_VERSION:
        for entry in entries.values():
            entry["key"] = None
    # The shards hold the rows. A shard the manifest does not list is listed again.
    for shard in sorted(shards.glob("*.jsonl")):
        entries.setdefault(shard.stem, {"key": None})
    report = IndexReport()
    present = set()
    datasets = Datasets(root)
    output = experiment / "output"
    for run in sorted(output.iterdir() if output.is_dir() else ()):
        archives = sorted(run.rglob(ARCHIVE)) if run.is_dir() else []
        if not archives:
            continue
        present.add(run.name)
        report.runs += 1
        key = archive_key(run, archives)
        entry = entries.get(run.name, {})
        shard = shards / f"{run.name}.jsonl"
        if entry.get("key") == key and shard.is_file():
            report.unchanged += 1
            report.keys[run.name] = key
            continue
        try:
            rows, superseded = _merge(shard, scan_run(run, root, datasets), entry.get("key"))
        except SCAN_ERRORS as exc:
            report.failed[run.name] = f"{type(exc).__name__}: {exc}"
            continue
        replace_file(
            shard,
            "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows),
        )
        entries[run.name] = {
            "key": key,
            "rows": len(rows),
            "scored": sum(bool(row.get("scored")) for row in rows),
            "superseded": sum(bool(row.get("superseded")) for row in rows),
            "indexed_at": _now(),
        }
        if superseded:
            report.superseded[run.name] = superseded
        report.scanned.append(run.name)
        report.keys[run.name] = key
        _write_manifest(path, entries)
    for run_id, entry in sorted(entries.items()):
        if run_id in present:
            entry.pop("missing_since", None)
        else:
            entry.setdefault("missing_since", _now())
            report.missing.append(run_id)
        if run_id not in report.failed and not (shards / f"{run_id}.jsonl").is_file():
            report.lost.append(run_id)
    _write_manifest(path, entries)
    return report


@dataclass
class ExcludedRuns:
    runs: int = 0
    rows: int = 0


def iter_rows(
    index: Path,
    fields: tuple[str, ...] | None = None,
    *,
    runs: RunFilter | None = None,
    excluded: ExcludedRuns | None = None,
) -> Iterator[dict]:
    """Read matching run shards, including those absent from the manifest."""
    for shard in sorted((index / "runs").glob("*.jsonl")):
        if runs is not None and not runs.allows(shard.stem):
            if excluded is not None:
                with shard.open() as stream:
                    excluded.rows += sum(1 for _ in stream)
                excluded.runs += 1
            continue
        for row in _shard_rows(shard):
            yield {name: row.get(name) for name in fields} if fields else row
