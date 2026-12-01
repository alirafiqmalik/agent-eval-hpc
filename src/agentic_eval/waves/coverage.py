"""Per phase: which results exist on its GPUs, which are in flight, and which are missing."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from agentic_eval.analysis.collect import timestamp
from agentic_eval.waves.config import Phase, WavesConfig
from agentic_eval.waves.inflight import IN_FLIGHT, Submitted

LAST = datetime.max.replace(tzinfo=UTC)


def _finish_order(row: dict) -> tuple:
    return (
        timestamp(row.get("finished_at")) or LAST,
        row.get("run_id") or "",
        row.get("trial") or "",
    )


def view(
    rows: Iterable[dict],
    gpu_names: Iterable[str] | None = None,
    *,
    mode: str = "earliest",
    verified_only: bool = False,
):
    """Scored rows from the allowed GPU device names, in the order they finished.

    'earliest' keeps one row per (benchmark, task, method): the first to finish, then the
    lowest run id. It never looks at the score. 'all' keeps every scored trial once, so a
    copied run folder does not count twice.
    """
    if mode not in ("earliest", "all"):
        raise ValueError(f"unknown view: {mode}")
    allowed = None if gpu_names is None else set(gpu_names)
    rows = sorted(
        (
            row
            for row in rows
            if row.get("scored")
            and (allowed is None or row.get("gpu_name") in allowed)
            and (not verified_only or row.get("verified") is True)
        ),
        key=_finish_order,
    )
    first: dict = {}
    for number, row in enumerate(rows):
        if mode == "all":
            key = row.get("trial") or number
        else:
            key = (row.get("benchmark"), row.get("task"), row.get("method"))
        first.setdefault(key, row)
    return list(first.values())


def attribute(config: WavesConfig, plan: dict, rows: Iterable[dict]) -> tuple[list[dict], Counter]:
    """Rename index rows to the config's benchmark and method names; drop rows outside them."""
    benchmarks = {benchmark.dataset: benchmark.name for benchmark in config.benchmarks.values()}
    planned = {
        name: {task for chunk in plan["benchmarks"][name]["chunks"] for task in chunk}
        for name in config.benchmarks
    }
    kept, skipped = [], Counter()
    for row in rows:
        bench = benchmarks.get(row.get("benchmark"))
        agent = {"import_path": row.get("import_path"), "name": row.get("method")}
        method = config.method_for(agent)
        reason = (
            "other model"
            if row.get("model") != config.model
            else "unknown dataset"
            if row.get("benchmark") is None
            else "dataset outside the config"
            if bench is None
            else "task outside the plan"
            if row.get("task") not in planned[bench]
            else "method outside the config"
            if method is None
            else None
        )
        if reason:
            skipped[reason] += 1
        else:
            kept.append({**row, "benchmark": bench, "method": method})
    return kept, skipped


@dataclass
class Chunk:
    wave: int
    benchmark: str
    tasks: list[str]
    done: Counter = field(default_factory=Counter)
    in_flight: Counter = field(default_factory=Counter)
    unknown: Counter = field(default_factory=Counter)
    missing: dict[str, tuple[str, ...]] = field(default_factory=dict)
    complete_tasks: int = 0

    @property
    def complete(self) -> bool:
        return self.complete_tasks == len(self.tasks)


@dataclass
class Coverage:
    phase: Phase
    chunks: list[Chunk]

    @property
    def incomplete_waves(self) -> list[int]:
        return sorted({chunk.wave for chunk in self.chunks if not chunk.complete})

    @property
    def complete(self) -> bool:
        return not self.incomplete_waves

    def last_open_wave(self, count: int = 1) -> int:
        """Waves up to the last one with results or work in flight are open, and so are
        the first `count` incomplete waves."""
        last = max(chunk.wave for chunk in self.chunks)
        if self.complete:
            return last
        started = [c.wave for c in self.chunks if c.done or c.in_flight or c.unknown]
        return max([*started, *self.incomplete_waves[:count]])


def phase_coverage(
    config: WavesConfig, plan: dict, rows: list[dict], submitted: list[Submitted], phase: Phase
) -> Coverage:
    allowed = [config.gpus[gpu].gpu_name for gpu in phase.covered_by]
    done = {
        (row["benchmark"], row["task"], row["method"])
        for row in view(rows, allowed, verified_only=config.verified_only)
    }
    ours = [run for run in submitted if run.gpu in phase.covered_by]
    flight = set().union(*(run.pairs for run in ours if run.kind in IN_FLIGHT))
    unknown = set().union(*(run.pairs for run in ours if run.kind == "unknown"))
    chunks = []
    for bench in config.benchmarks:
        for wave, tasks in enumerate(plan["benchmarks"][bench]["chunks"], 1):
            chunk = Chunk(wave, bench, tasks)
            for task in tasks:
                lacking = []
                for method in config.methods:
                    pair = (bench, task, method)
                    if pair in done:
                        chunk.done[method] += 1
                    elif pair in flight:
                        chunk.in_flight[method] += 1
                    elif pair in unknown:
                        chunk.unknown[method] += 1
                    else:
                        lacking.append(method)
                if lacking:
                    chunk.missing[task] = tuple(lacking)
                chunk.complete_tasks += all((bench, task, m) in done for m in config.methods)
            chunks.append(chunk)
    return Coverage(phase, chunks)


def active_phase(coverages: list[Coverage]) -> Coverage | None:
    """The first enabled, incomplete phase whose 'after' phase is complete."""
    complete = {coverage.phase.name: coverage.complete for coverage in coverages}
    return next(
        (
            coverage
            for coverage in coverages
            if coverage.phase.enabled
            and not coverage.complete
            and (coverage.phase.after is None or complete[coverage.phase.after])
        ),
        None,
    )


def phase_state(coverage: Coverage, coverages: list[Coverage], active: Coverage | None) -> str:
    phase = coverage.phase
    if coverage.complete:
        return "complete"
    if not phase.enabled:
        return "disabled"
    if coverage is active:
        return "active"
    after = next((c for c in coverages if c.phase.name == phase.after), None)
    return f"waiting for {phase.after}" if after and not after.complete else "queued"


def gpu_counts(config: WavesConfig, rows: list[dict]) -> list[dict]:
    """Rows per GPU device. Unverified rows lack a hardware record that says verified: true."""
    counts: dict[str | None, dict] = {}
    for row in rows:
        entry = counts.setdefault(
            row.get("gpu_name"), {"rows": 0, "scored": 0, "unverified": 0, "runs": set()}
        )
        entry["rows"] += 1
        entry["scored"] += bool(row.get("scored"))
        entry["unverified"] += row.get("verified") is not True
        entry["runs"].add(row.get("run_id"))
    return [
        {
            "gpu": config.gpu_for(name),
            "gpu_name": name,
            "rows": entry["rows"],
            "scored": entry["scored"],
            "unverified": entry["unverified"],
            "runs": len(entry["runs"]),
        }
        for name, entry in sorted(counts.items(), key=lambda item: str(item[0]))
    ]


def phase_report(config: WavesConfig, coverage: Coverage, state: str, waves: int) -> dict:
    last = coverage.last_open_wave(waves)
    opened = [chunk for chunk in coverage.chunks if chunk.wave <= last]
    table = []
    for bench in config.benchmarks:
        chunks = [chunk for chunk in opened if chunk.benchmark == bench]
        planned = sum(len(chunk.tasks) for chunk in chunks)
        for method in config.methods:
            counts = {
                name: sum(getattr(chunk, name)[method] for chunk in chunks)
                for name in ("done", "in_flight", "unknown")
            }
            table.append(
                {
                    "benchmark": bench,
                    "method": method,
                    "planned": planned,
                    **counts,
                    "missing": planned - sum(counts.values()),
                }
            )
    phase = coverage.phase
    return {
        "name": phase.name,
        "state": state,
        "enabled": phase.enabled,
        "covered_by": list(phase.covered_by),
        "run_on": phase.run_on,
        "after": phase.after,
        "complete": coverage.complete,
        "incomplete_waves": coverage.incomplete_waves,
        "open_waves": last,
        "benchmarks": table,
        "chunks": [
            {
                "wave": chunk.wave,
                "benchmark": chunk.benchmark,
                "tasks": len(chunk.tasks),
                "complete_tasks": chunk.complete_tasks,
                "done_pairs": sum(chunk.done.values()),
                "in_flight_pairs": sum(chunk.in_flight.values()),
                "unknown_pairs": sum(chunk.unknown.values()),
                "missing_pairs": sum(len(methods) for methods in chunk.missing.values()),
            }
            for chunk in coverage.chunks
        ],
    }
