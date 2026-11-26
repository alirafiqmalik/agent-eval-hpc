import csv
import json
from collections import Counter
from dataclasses import asdict
from itertools import permutations
from pathlib import Path
from statistics import mean
from typing import Literal

from .collect import timestamp
from .rows import PairOutcome, System, TrialRow
from .stats import (
    bootstrap_mean,
    coverage,
    distribution,
    group_by,
    mcnemar_exact,
    paired_bootstrap_ci,
    wilson,
    win_summary,
)


def trial_record(trial: TrialRow) -> dict:
    record = asdict(trial)
    extras = record.pop("extras")
    rewards = record.pop("rewards")
    return record | extras | {f"reward.{key}": value for key, value in rewards.items()}


def field_key(row: dict, fields: tuple[str, ...]) -> System:
    return tuple(row.get(field) for field in fields)


def system_name(system: System) -> str:
    return json.dumps(system, ensure_ascii=False, separators=(",", ":"))


def total_tokens(row: dict) -> int | None:
    input_tokens, output_tokens = row["input_tokens"], row["output_tokens"]
    return (
        input_tokens + output_tokens
        if input_tokens is not None and output_tokens is not None
        else None
    )


def summarize(rows: list[dict], expected: list[str] | None = None) -> dict:
    scores = [row["score"] for row in rows if row["score"] is not None]
    binary = bool(scores) and all(score in (0, 1) for score in scores)
    passed = scores.count(1) if binary else None
    primary_eligible = len(scores) + sum(not row["scored"] for row in rows)
    low, high = wilson(passed, len(scores)) if binary else bootstrap_mean(scores)
    errors = Counter(row["exception_type"] for row in rows if row["exception_type"])
    wall_s = 0.0
    for job in group_by(rows, lambda row: (row["run_dir"], row["job_name"])).values():
        intervals = [
            (start, end)
            for row in job
            if (start := timestamp(row["started_at"]))
            and (end := timestamp(row["finished_at"]))
            and end >= start
        ]
        if intervals:
            wall_s += (
                max(end for _, end in intervals) - min(start for start, _ in intervals)
            ).total_seconds()
    cost = [row["cost_usd"] for row in rows if row["cost_usd"] is not None]
    return dict(
        n=len(rows),
        scored=sum(row["scored"] for row in rows),
        primary_scored=len(scores),
        passed=passed,
        accuracy=mean(scores) if binary else None,
        accuracy_all_trials=passed / primary_eligible if binary else None,
        mean_score=mean(scores) if scores else None,
        ci_low=low,
        ci_high=high,
        errors=sum(errors.values()),
        errors_by_type=dict(errors),
        trials_per_hour=len(rows) * 3600 / wall_s if wall_s else None,
        cost_reported=len(cost),
        reported_cost_usd=sum(cost) if cost else None,
        **coverage((row["item"] for row in rows if row["scored"]), expected),
    )


def metrics(rows: list[dict], names: tuple[str, ...], *percentiles: int) -> dict:
    return {
        f"{name}_{stat}": value
        for name in names
        for stat, value in distribution((row.get(name) for row in rows), *percentiles).items()
    }


def group_columns(groups: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"group.{field}" if field == "scored" else field for field in groups)


def scorecards(
    rows: list[dict], groups: tuple[str, ...], expected: list[str] | None = None
) -> list[dict]:
    records = []
    for (system, group), trials in group_by(
        rows, lambda row: (row["system"], field_key(row, groups))
    ).items():
        records.append(
            {"system": system, **dict(zip(group_columns(groups), group, strict=True))}
            | summarize(trials, expected)
            | metrics(
                trials,
                (
                    "input_tokens",
                    "output_tokens",
                    "cache_tokens",
                    "total_tokens",
                    "agent_execution_s",
                ),
                50,
                95,
            )
        )
    return records


def read_pairs(path: Path) -> list[PairOutcome]:
    pairs = []
    seen = set()
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"item", "system_a", "system_b", "winner"} <= set(reader.fieldnames or []):
            raise ValueError("Judge CSV needs item,system_a,system_b,winner columns")
        for row in reader:
            item, a, b, winner = (
                row.get(field) for field in ("item", "system_a", "system_b", "winner")
            )
            if not item or not a or not b or a == b or winner not in ("a", "b", "tie"):
                raise ValueError(f"Invalid judge outcome at row {reader.line_num} in {path}")
            key = (item, *sorted((a, b)))
            if key in seen:
                raise ValueError(f"Duplicate judge comparison at row {reader.line_num} in {path}")
            seen.add(key)
            pairs.append(PairOutcome(item, a, b, winner))
    return pairs


def compare(rows: list[dict], judged: list[PairOutcome] | None) -> list[dict]:
    systems = sorted({row["system"] for row in rows})
    scores = {
        system: {
            item: [row["score"] for row in trials]
            for item, trials in group_by(
                (row for row in trials if row["score"] is not None), lambda row: row["item"]
            ).items()
        }
        for system, trials in group_by(rows, lambda row: row["system"]).items()
    }
    if judged is not None:
        systems = sorted(
            set(systems) | {s for pair in judged for s in (pair.system_a, pair.system_b)}
        )
    by_pair = group_by(judged or [], lambda pair: (pair.system_a, pair.system_b))
    records = []
    reverse = {"a": "b", "b": "a", "tie": "tie"}
    for a, b in permutations(systems, 2):
        row = dict(system_a=a, system_b=b, source="judge" if judged is not None else "reward")
        if judged is not None:
            outcomes = by_pair.get((a, b), []) + [
                PairOutcome(pair.item, a, b, reverse[pair.outcome])
                for pair in by_pair.get((b, a), [])
            ]
        else:
            shared = sorted(scores[a].keys() & scores[b].keys())
            aa, bb, outcomes = [], [], []
            binary_once = bool(shared)
            for item in shared:
                left, right = scores[a][item], scores[b][item]
                x, y = mean(left), mean(right)
                binary_once &= len(left) == len(right) == 1 and x in (0, 1) and y in (0, 1)
                aa.append(x)
                bb.append(y)
                outcome: Literal["a", "b", "tie"] = "a" if x > y else "b" if x < y else "tie"
                outcomes.append(PairOutcome(item, a, b, outcome))
            lo, hi = paired_bootstrap_ci(aa, bb)
            row.update(
                mean_difference=mean(aa) - mean(bb) if shared else None,
                difference_ci_low=lo,
                difference_ci_high=hi,
                mcnemar_p=mcnemar_exact(
                    sum(x > y for x, y in zip(aa, bb, strict=True)),
                    sum(x < y for x, y in zip(aa, bb, strict=True)),
                )
                if binary_once
                else None,
            )
        records.append(row | win_summary(outcomes))
    return records
