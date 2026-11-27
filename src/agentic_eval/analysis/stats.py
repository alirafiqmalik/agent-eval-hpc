import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from random import Random
from statistics import mean

from .rows import PairOutcome


def percentile(sorted_values: Sequence[float], p: float) -> float:
    position = p * (len(sorted_values) - 1)
    lower = math.floor(position)
    return sorted_values[lower] + (position - lower) * (
        sorted_values[math.ceil(position)] - sorted_values[lower]
    )


def distribution(values: Iterable[float | None], *percentiles: int) -> dict:
    ordered = sorted(value for value in values if value is not None)
    return {
        "n": len(ordered),
        "mean": mean(ordered) if ordered else None,
        **{f"p{p}": percentile(ordered, p / 100) if ordered else None for p in percentiles},
    }


def wilson(successes: int, n: int) -> tuple[float | None, float | None]:
    if not 0 <= successes <= n:
        raise ValueError("Wilson requires 0 <= successes <= n")
    if n == 0:
        return None, None
    z = 1.959963984540054
    p = successes / n
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return max(center - margin, 0), min(center + margin, 1)


def bootstrap_mean(values: Sequence[float], *, seed: int = 0, draws: int = 2000) -> tuple:
    if not values:
        return None, None
    if min(values) == max(values):
        return values[0], values[0]
    rng = Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws))
    return percentile(means, 0.025), percentile(means, 0.975)


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], *, seed: int = 0) -> tuple:
    return bootstrap_mean([x - y for x, y in zip(a, b, strict=True)], seed=seed)


def mcnemar_exact(wins: int, losses: int) -> float:
    if min(wins, losses) < 0:
        raise ValueError("Discordant counts must be nonnegative")
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (1 << (n - 1)))


def holm(p_values: Sequence[float]) -> list[float]:
    """Return Holm-adjusted p-values in the original input order."""
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("Holm requires p-values in [0, 1]")
    ordered = sorted(enumerate(p_values), key=lambda entry: entry[1])
    adjusted = [0.0] * len(ordered)
    largest = 0.0
    for remaining, (index, p) in zip(range(len(ordered), 0, -1), ordered, strict=True):
        largest = min(1.0, max(largest, remaining * p))
        adjusted[index] = largest
    return adjusted


def win_summary(pairs: Sequence[PairOutcome]) -> dict:
    points = [{"a": 1.0, "b": 0.0, "tie": 0.5}[pair.outcome] for pair in pairs]
    n = len(points)
    wins, ties, losses = (points.count(point) for point in (1, 0.5, 0))
    lo, hi = bootstrap_mean(points)
    decisive_lo, decisive_hi = wilson(wins, wins + losses)
    return dict(
        n=n,
        wins=wins,
        ties=ties,
        losses=losses,
        win_rate=mean(points) if points else None,
        win_ci_low=lo,
        win_ci_high=hi,
        decisive_rate=wins / (wins + losses) if wins + losses else None,
        decisive_ci_low=decisive_lo,
        decisive_ci_high=decisive_hi,
    )


def group_by[T, K](rows: Iterable[T], key: Callable[[T], K]) -> dict[K, list[T]]:
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return dict(groups)


def coverage(scored: Iterable[str], expected: Iterable[str] | None = None) -> dict:
    scored_items = set(scored)
    expected_items = set(expected) if expected is not None else None
    return {
        "expected_cells": len(expected_items) if expected_items is not None else None,
        "scored_cells": len(
            scored_items if expected_items is None else scored_items & expected_items
        ),
        "missing_items": sorted(expected_items - scored_items)
        if expected_items is not None
        else None,
    }
