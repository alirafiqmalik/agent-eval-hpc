import csv
import json
from argparse import ArgumentParser, Namespace
from dataclasses import asdict, fields, replace
from pathlib import Path

from .collect import collect
from .plots import plot_report
from .rows import PHASES, Allocation, CallRow, GpuSample, TrialRow
from .stats import group_by
from .tables import (
    compare,
    field_key,
    group_columns,
    metrics,
    read_pairs,
    scorecards,
    summarize,
    system_name,
    total_tokens,
    trial_record,
)
from .vllm import METRICS as VLLM_METRICS

TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_tokens", "total_tokens")
LATENCY_FIELDS = ("latency_s", "ttft_s")
GPU_FIELDS = ("util_pct", "memory_mib", "power_w")
PAIR_FIELDS = (
    "system_a",
    "system_b",
    "source",
    "n",
    "wins",
    "ties",
    "losses",
    "win_rate",
    "win_ci_low",
    "win_ci_high",
    "decisive_rate",
    "decisive_ci_low",
    "decisive_ci_high",
    "mean_difference",
    "difference_ci_low",
    "difference_ci_high",
    "mcnemar_p",
)


def columns(model) -> tuple[str, ...]:
    return tuple(field.name for field in fields(model))


def write_csv(path: Path, rows: list[dict], base_fields: tuple[str, ...]) -> None:
    names = dict.fromkeys((*base_fields, *(key for row in rows for key in row)))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, names)
        writer.writeheader()
        writer.writerows(
            {
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list))
                else value
                for key, value in row.items()
            }
            for row in rows
        )


def markdown_table(rows: list[dict], names: tuple[str, ...]) -> str:
    if not rows:
        return "No data available."

    def display(value) -> str:
        if value is None:
            return "—"
        text = f"{value:.4g}" if isinstance(value, float) else str(value)
        return text.replace("|", "&#124;").replace("\n", " ")

    header = "| " + " | ".join(names) + " |"
    line = "| " + " | ".join("---" for _ in names) + " |"
    body = ["| " + " | ".join(display(row.get(name)) for name in names) + " |" for row in rows]
    return "\n".join((header, line, *body))


def write_report(
    runs: list[Path],
    out: Path,
    *,
    system: tuple[str, ...] = ("agent", "model"),
    group: tuple[str, ...] = (),
    pairs: Path | None = None,
    baseline: str | None = None,
    expected: list[str] | None = None,
    dedupe: bool = False,
    from_archive: bool = False,
) -> Path:
    data = collect(runs, from_archive=from_archive)
    trials = [trial_record(trial) for trial in data.trials]
    known_fields = set(columns(TrialRow)) - {"rewards", "extras"}
    available = known_fields | {key for row in trials for key in row}
    unknown = [
        key
        for key in (*system, *group)
        if key not in available and not key.startswith(("detail.", "meta.", "reward."))
    ]
    if unknown:
        raise ValueError(f"Unknown report fields: {', '.join(unknown)}")
    for row in trials:
        row["system"] = system_name(field_key(row, system))
        row["total_tokens"] = total_tokens(row)
    if dedupe:
        trials = first_scored(trials)
    kept = {row["trial_key"] for row in trials}
    systems = group_by(trials, lambda row: row["system"])
    calls = [asdict(call) for call in data.calls if call.trial_key in kept]
    trial_systems = {row["trial_key"]: row["system"] for row in trials}
    for call in calls:
        call["system"] = trial_systems[call["trial_key"]]
    gpu = [asdict(sample) for sample in data.gpu_samples]
    overall = scorecards(trials, (), expected)
    scorecard = scorecards(trials, group) if group else overall
    category_fields = ("detail.benchmark", "detail.category")
    categories = scorecards(trials, category_fields)
    judged = None
    if pairs is not None:
        judged = read_pairs(pairs)
    if judged is not None and system == ("agent", "model"):
        aliases = group_by(
            (row for row in trials if row["model"] and row["agent"]),
            lambda row: f"{row['model']}|{row['agent']}",
        )
        names = {alias: {row["system"] for row in rows} for alias, rows in aliases.items()}
        resolved = {
            alias: next(iter(matches))
            for alias, matches in names.items()
            if len(matches) == 1 and alias not in systems
        }
        judged = [
            replace(
                pair,
                system_a=resolved.get(pair.system_a, pair.system_a),
                system_b=resolved.get(pair.system_b, pair.system_b),
            )
            for pair in judged
        ]
        baseline = resolved.get(baseline, baseline)
    pairwise = compare(trials, judged)
    if (
        baseline is not None
        and baseline not in systems
        and all(row["system_b"] != baseline for row in pairwise)
    ):
        raise ValueError(f"Unknown baseline {baseline!r}. Systems: {', '.join(systems)}")
    vs_baseline = [row for row in pairwise if row["system_b"] == baseline]

    token_lengths = [
        {"system": name} | metrics(rows, TOKEN_FIELDS, 50, 95) for name, rows in systems.items()
    ]
    latencies = [
        {"system": name, "kind": kind, "steps": len(rows)} | metrics(rows, LATENCY_FIELDS, 50, 95)
        for (name, kind), rows in group_by(calls, lambda row: (row["system"], row["kind"])).items()
    ]
    phases = [
        {"system": name} | metrics(rows, tuple(f"{p}_s" for p in PHASES), 50, 95)
        for name, rows in systems.items()
    ]
    gpu_summary = [
        {"allocation_id": key, "samples": len(rows)} | metrics(rows, GPU_FIELDS, 50, 90)
        for key, rows in group_by(gpu, lambda row: row["allocation_id"]).items()
    ]
    rewards = []
    for name, rows in systems.items():
        for reward in sorted({key for row in rows for key in row if key.startswith("reward.")}):
            rewards.append(
                {"system": name, "reward_key": reward}
                | metrics([{"value": row.get(reward)} for row in rows], ("value",), 50, 95)
            )
    score_fields = (*summarize([]), *metrics([], (*TOKEN_FIELDS, "agent_execution_s"), 50, 95))
    tables = {
        "trials": (
            trials,
            (*[key for key in columns(TrialRow) if key in known_fields], "system", "total_tokens"),
        ),
        "calls": (calls, (*columns(CallRow), "system")),
        "allocations": ([asdict(row) for row in data.allocations], columns(Allocation)),
        "gpu_samples": (gpu, columns(GpuSample)),
        "vllm_metrics": (data.vllm_metrics, ("run_dir", *VLLM_METRICS)),
        "scorecard": (scorecard, ("system", *group_columns(group), *score_fields)),
        "per_category": (categories, ("system", *category_fields, *score_fields)),
        "pairwise": (pairwise, PAIR_FIELDS),
        "vs_baseline": (vs_baseline, PAIR_FIELDS),
        "token_lengths": (token_lengths, ("system", *metrics([], TOKEN_FIELDS, 50, 95))),
        "latency": (latencies, ("system", "kind", "steps", *metrics([], LATENCY_FIELDS, 50, 95))),
        "phase_timing": (phases, ("system", *metrics([], tuple(f"{p}_s" for p in PHASES), 50, 95))),
        "gpu_summary": (
            gpu_summary,
            ("allocation_id", "samples", *metrics([], GPU_FIELDS, 50, 90)),
        ),
        "rewards": (rewards, ("system", "reward_key", *metrics([], ("value",), 50, 95))),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, (rows, names) in tables.items():
        write_csv(out / f"{name}.csv", rows, names)
    plots, plot_note = plot_report(out, systems, overall, calls, pairwise, phases, gpu)
    report = {
        "system_fields": system,
        "group_fields": group,
        "baseline": baseline,
        "job_results_skipped": data.job_results,
        "malformed_results_skipped": data.malformed_results,
        "overall": overall,
        "tables": {name: f"{name}.csv" for name in tables},
        "plots": plots,
        "plot_note": plot_note,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    notes = [
        "# Harbor run report",
        f"Read {len(trials)} trials. Skipped {data.job_results} job results and "
        f"{data.malformed_results} malformed results.",
        f"System IDs are JSON arrays of {', '.join(system)}.",
        "Scored trials have at least one numeric reward. Accuracy uses binary primary "
        "rewards. The all-trials rate also counts unscored trials as failures. Trials scored "
        "on other reward dimensions alone appear in the rewards table.",
        "Score intervals use 95% Wilson bounds for binary scores and bootstrap bounds for "
        "other means. Pairwise comparisons use shared scored item IDs and average repeated "
        "scores per item. Item IDs use benchmark or dataset plus task name. "
        "Judge CSV columns are `item,system_a,system_b,winner`, with `a`, `b`, or `tie` as winner.",
        "Trials per hour uses summed job spans between the first trial start and last trial "
        "finish for each row. Cost sums reported USD values. The call table lists ATIF agent "
        "steps with metrics. Total LLM calls and attempt indexes require explicit telemetry. "
        "Blank values indicate "
        "missing or inapplicable data.",
    ]
    summary_fields = (
        "system",
        "n",
        "scored",
        "passed",
        "accuracy",
        "accuracy_all_trials",
        "mean_score",
        "ci_low",
        "ci_high",
        "errors",
        "trials_per_hour",
    )
    notes += ["## Overall", markdown_table(overall, summary_fields)]
    if group:
        notes += [
            "## Scorecard",
            markdown_table(scorecard, ("system", *group_columns(group), *summary_fields[1:])),
        ]
    if expected is not None:
        notes += [
            "## Coverage",
            markdown_table(overall, ("system", "expected_cells", "scored_cells", "missing_items")),
        ]
    for name, title, selected in (
        ("per_category", "Per-category scores", ("system", *category_fields, *summary_fields[1:9])),
        ("pairwise", "Pairwise win rates", PAIR_FIELDS[:9]),
        ("vs_baseline", "Baseline comparisons", PAIR_FIELDS[:9]),
        (
            "token_lengths",
            "Token lengths",
            (
                "system",
                "total_tokens_n",
                "total_tokens_mean",
                "total_tokens_p50",
                "total_tokens_p95",
            ),
        ),
        (
            "latency",
            "Call latency",
            (
                "system",
                "kind",
                "latency_s_n",
                "latency_s_p50",
                "latency_s_p95",
                "ttft_s_p50",
                "ttft_s_p95",
            ),
        ),
        ("phase_timing", "Trial phases", ("system", *(f"{p}_s_p50" for p in PHASES))),
        (
            "gpu_summary",
            "GPU utilization",
            ("allocation_id", "samples", "util_pct_mean", "util_pct_p50", "util_pct_p90"),
        ),
    ):
        notes += [f"## {title}", markdown_table(tables[name][0], selected)]
    notes += ["## Data files", "\n".join(f"- [{name}.csv]({name}.csv)" for name in tables)]
    notes += ["## Plots", plot_note or "\n".join(f"- [{name}]({name})" for name in plots)]
    path = out / "report.md"
    path.write_text("\n\n".join(notes) + "\n")
    return path


def comma_fields(value: str) -> tuple[str, ...]:
    names = tuple(field.strip() for field in value.split(","))
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Report fields must be nonempty and unique")
    return names


def add_report_parser(actions) -> None:
    command: ArgumentParser = actions.add_parser("report", help="summarize fetched Harbor runs")
    command.add_argument("runs", metavar="RUN_DIR", nargs="+", type=Path)
    command.add_argument(
        "--from-archive", action="store_true", help="read archives even if logs exist"
    )
    command.add_argument("--out", required=True, type=Path)
    command.add_argument("--system", default="agent,model", help="fields that identify a system")
    command.add_argument("--group", help="comma-separated scorecard grouping fields")
    command.add_argument("--pairs", type=Path, help="judge CSV with item,system_a,system_b,winner")
    command.add_argument("--baseline", help="system ID as shown in scorecard.csv")
    command.add_argument("--expected-items", type=Path, help="expected item IDs, one per line")
    command.add_argument(
        "--dedupe",
        action="store_true",
        help="keep the first scored trial per system and item across reruns",
    )


def first_scored(trials: list[dict]) -> list[dict]:
    """Keep one trial per system and item: the first scored one, in run-directory order."""
    kept: dict[tuple, dict] = {}
    for row in trials:
        key = (row["system"], row["item"])
        if key not in kept or (row["scored"] and not kept[key]["scored"]):
            kept[key] = row
    return list(kept.values())


def run_report(args: Namespace) -> Path:
    expected = None
    if args.expected_items is not None:
        expected = [
            line.strip() for line in args.expected_items.read_text().splitlines() if line.strip()
        ]
    return write_report(
        args.runs,
        args.out,
        system=comma_fields(args.system),
        group=comma_fields(args.group) if args.group is not None else (),
        pairs=args.pairs,
        baseline=args.baseline,
        expected=expected,
        dedupe=args.dedupe,
        from_archive=args.from_archive,
    )
