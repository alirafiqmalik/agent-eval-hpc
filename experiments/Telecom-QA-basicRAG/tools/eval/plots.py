"""Build final Telecom QA figures and tables from report and judge exports."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from agentic_eval.analysis.stats import bootstrap_mean, wilson

SIZES = (4, 8, 14, 32)
# Closed-book is the gray no-retrieval reference; the retrieval conditions use
# categorical slots that pass CVD and normal-vision separation on white.
COLORS = {"closed-book": "#4B5563", "basic-rag": "#257DE0", "telco-rag": "#F47230"}
STYLES = {"closed-book": "o-", "basic-rag": "s--", "telco-rag": "D:"}
# Later conditions keep a fixed slot, so adding one never repaints another.
EXTRA_STYLES = {"deepspecs": ("#00B894", "^-.")}
FALLBACK_COLORS = ("#F2A600", "#EE7FAC", "#008A17", "#6A4CE2", "#EC4647")
SYSTEMS = [(size, condition) for size in SIZES for condition in COLORS]
ANCHOR = (32, "closed-book")
BENCHMARK = "detail.benchmark"
CATEGORY = "detail.category"
RESOURCES = ("input_tokens_mean", "output_tokens_mean", "latency_s_p50", "latency_s_p95")


def read_rows(directory, name):
    with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def system_id(model, condition):
    match = re.fullmatch(r"Qwen/Qwen3-(4|8|14|32)B", model)
    if not match or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", condition):
        raise ValueError(f"Unexpected Telecom QA system: {model}, {condition}")
    return int(match[1]), condition


def conditions(systems):
    return (*COLORS, *sorted({condition for _, condition in systems} - COLORS.keys()))


def series_style(condition):
    if condition in COLORS:
        return COLORS[condition], STYLES[condition]
    if condition in EXTRA_STYLES:
        return EXTRA_STYLES[condition]
    digest = hashlib.sha256(condition.encode()).digest()
    color = FALLBACK_COLORS[digest[0] % len(FALLBACK_COLORS)]
    markers = "vP*Xh<>"
    return color, markers[digest[2] % len(markers)] + "-."


def report_system(row):
    condition, model = json.loads(row["system"])
    return system_id(model, condition)


def number(row, field):
    value = row.get(field)
    return float(value) if value else None


def accuracy(row):
    return tuple(number(row, field) for field in ("accuracy", "ci_low", "ci_high"))


def read_report(directory):
    by_category = defaultdict(dict)
    counts = defaultdict(lambda: [0, 0])
    for row in read_rows(directory, "per_category"):
        if row[BENCHMARK] != "teleqna" or not row[CATEGORY]:
            continue
        system = report_system(row)
        by_category[row[CATEGORY]][system] = accuracy(row)
        counts[system][0] += int(row.get("passed") or 0)
        counts[system][1] += int(row.get("primary_scored") or 0)

    overall = {
        system: (passed / scored, *wilson(passed, scored))
        for system, (passed, scored) in counts.items()
        if scored
    }
    # A benchmark-grouped scorecard has exact totals. A category-grouped one
    # needs the pooled counts above, since category sizes differ.
    for row in read_rows(directory, "scorecard"):
        if row.get(BENCHMARK) == "teleqna" and not row.get(CATEGORY):
            overall[report_system(row)] = accuracy(row)

    resources = defaultdict(dict)
    for row in read_rows(directory, "token_lengths"):
        resources[report_system(row)].update({field: number(row, field) for field in RESOURCES[:2]})
    for row in read_rows(directory, "latency"):
        if row["kind"] == "final":
            resources[report_system(row)].update(
                {field: number(row, field) for field in RESOURCES[2:]}
            )
    return overall, dict(sorted(by_category.items())), resources


def read_judge(*directories):
    matchups = defaultdict(list)
    scores = defaultdict(list)
    systems = set(SYSTEMS)
    for directory in directories:
        for row in read_rows(directory, "pairs"):
            a, b = (system_id(*row[field].split("|")) for field in ("system_a", "system_b"))
            points = {"a": 1.0, "b": 0.0, "tie": 0.5}[row["winner"]]
            matchups[a, b].append(points)
            matchups[b, a].append(1 - points)
            systems.update((a, b))
        for row in read_rows(directory, "pointwise"):
            system = system_id(*row["system"].split("|"))
            scores[system].append(float(row["score"]))
            systems.add(system)

    def estimate(values):
        return (mean(values), *bootstrap_mean(values)) if values else (None, None, None)

    return (
        {system: estimate(matchups[system, (system[0], "closed-book")]) for system in systems},
        {system: estimate(matchups[system, (system[0], "basic-rag")]) for system in systems},
        {system: estimate(matchups[system, ANCHOR]) for system in systems},
        {system: estimate(scores[system]) for system in systems},
    )


def size_axis(ax):
    ax.set(xscale="log", xlim=(3.4, 38), xlabel="Model parameters (billions)")
    ax.set_xticks(SIZES, labels=[str(size) for size in SIZES])
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB")


def size_series(ax, condition, values):
    estimates = [values.get((size, condition), (None, None, None)) for size in SIZES]
    color, style = series_style(condition)
    ax.plot(
        SIZES,
        [value for value, _, _ in estimates],
        style,
        color=color,
        label=condition,
        markerfacecolor="none" if condition == "telco-rag" else color,
        markersize=8 if condition == "telco-rag" else 5,
    )
    for size, (value, low, high) in zip(SIZES, estimates, strict=True):
        if value is not None and low is not None and high is not None:
            ax.errorbar(
                size,
                value,
                yerr=[[max(0, value - low)], [max(0, high - value)]],
                color=color,
                capsize=3,
            )


def plot_accuracy(out, overall, categories):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    panels = {"Overall": overall, **categories}
    fig, axes = plt.subplots(
        (len(panels) + 2) // 3, 3, figsize=(11, 6), sharey=True, layout="constrained"
    )
    names = conditions(system for values in panels.values() for system in values)
    for ax, (title, values) in zip(axes.flat, panels.items(), strict=False):
        for condition in names:
            size_series(ax, condition, values)
        size_axis(ax)
        ax.set(title=title, ylim=(-0.02, 1.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle("TeleQnA accuracy with 95% Wilson intervals")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.savefig(out / "teleqna_accuracy_by_size.png", dpi=160)
    plt.close(fig)


def plot_judge(out, judge):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    names = conditions(system for values in judge for system in values)
    for ax, values, title in zip(
        axes,
        judge,
        (
            "Win rate vs own closed-book",
            "Win rate vs own basic RAG",
            "Win rate vs 32B closed-book",
            "Mean pointwise score",
        ),
        strict=True,
    ):
        for condition in names:
            size_series(ax, condition, values)
        size_axis(ax)
        ax.set_title(title)
        if all(value is None for value, _, _ in values.values()):
            ax.text(0.5, 0.42, "No judge data", ha="center", transform=ax.transAxes)
    for ax in axes[:-1]:
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.axhline(0.5, color="#9CA3AF", linestyle="--", linewidth=1, zorder=0)
    axes[-1].set_ylim(-0.1, 5.1)
    fig.suptitle("DeepSpecs-QA judge results with 95% bootstrap intervals")
    fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.savefig(out / "deepspecs_judge.png", dpi=160)
    plt.close(fig)


def plot_resources(out, resources):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    names = conditions(resources)
    for ax, field, title in zip(
        axes.flat,
        RESOURCES,
        (
            "Mean input tokens",
            "Mean output tokens",
            "p50 final-call latency (s)",
            "p95 final-call latency (s)",
        ),
        strict=True,
    ):
        values = {system: (row.get(field), None, None) for system, row in resources.items()}
        for condition in names:
            size_series(ax, condition, values)
        size_axis(ax)
        ax.set(title=title, ylim=(0, None))
    fig.suptitle("Token lengths and final-call latency across benchmarks")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.savefig(out / "tokens_latency.png", dpi=160)
    plt.close(fig)


def write_summary(out, overall, categories, resources, judge):
    own, basic, anchor, points = judge
    observed = set(overall) | set(resources) | set().union(*categories.values(), *judge)
    systems = set(SYSTEMS) | observed
    columns = [
        "model",
        "condition",
        "teleqna_accuracy",
        "teleqna_ci_low",
        "teleqna_ci_high",
        *[f"teleqna_accuracy_{category}" for category in categories],
        "teleqna_gain_pp",
        "deepspecs_win_vs_closed_book",
        "deepspecs_win_vs_basic_rag",
        "deepspecs_win_vs_anchor",
        "deepspecs_mean_pointwise",
        *RESOURCES[:3],
    ]
    labels = [
        "Model",
        "Condition",
        "TeleQnA accuracy [95% CI]",
        *categories,
        "RAG gain (pp)",
        "DeepSpecs vs own closed-book",
        "DeepSpecs vs own basic RAG",
        "DeepSpecs vs 32B closed-book",
        "Pointwise (0–5)",
        "Mean input tokens",
        "Mean output tokens",
        "p50 final latency (s)",
    ]

    def percent(value):
        return "—" if value is None else f"{value:.1%}"

    def decimal(value):
        return "—" if value is None else f"{value:.2f}"

    markdown = [
        "# Telecom QA summary",
        "",
        "DeepSpecs pairwise win rates credit ties as half a win. A dash indicates missing data "
        "or an inapplicable comparison.",
        "",
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join("---" for _ in labels) + " |",
    ]
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        names = conditions(systems)
        for size, condition in sorted(
            systems, key=lambda system: (system[0], names.index(system[1]))
        ):
            system = size, condition
            missing = (None, None, None)
            value, low, high = overall.get(system, missing)
            baseline = overall.get((size, "closed-book"), missing)[0]
            gain = (
                100 * (value - baseline)
                if condition != "closed-book" and value is not None and baseline is not None
                else None
            )
            category_values = [values.get(system, missing)[0] for values in categories.values()]
            win_own, win_basic, win_anchor, pointwise = (
                metric.get(system, missing)[0] for metric in (own, basic, anchor, points)
            )
            usage = [resources.get(system, {}).get(field) for field in RESOURCES[:3]]
            model = f"Qwen/Qwen3-{size}B"
            writer.writerow(
                [
                    model,
                    condition,
                    value,
                    low,
                    high,
                    *category_values,
                    gain,
                    win_own,
                    win_basic,
                    win_anchor,
                    pointwise,
                    *usage,
                ]
            )
            interval = percent(value)
            if low is not None and high is not None:
                interval += f" [{percent(low)}, {percent(high)}]"
            cells = [
                model,
                condition,
                interval,
                *map(percent, category_values),
                decimal(gain),
                percent(win_own),
                percent(win_basic),
                percent(win_anchor),
                decimal(pointwise),
                *map(decimal, usage),
            ]
            markdown.append("| " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--judge", nargs="+", action="extend", default=[], type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    overall, categories, resources = read_report(args.report)
    judge = read_judge(*args.judge)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_accuracy(args.out, overall, categories)
    if args.judge:
        plot_judge(args.out, judge)
    plot_resources(args.out, resources)
    write_summary(args.out, overall, categories, resources, judge)


if __name__ == "__main__":
    main()
