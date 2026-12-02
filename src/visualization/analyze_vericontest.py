"""Analyze saved VeriContest pilots without rerunning inference."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/vericontest-experiment/output/model-comparison/results"

RUNS = [
    {
        "folder": "vericontest-experiment/output/vericontest-pilot-001",
        "label": "Qwen 7B\nL40S",
        "parameters_b": 7,
        "gpu": "L40S",
    },
    {
        "folder": ("vericontest-qwen14b-experiment/output/vericontest-qwen14b-a100-pilot-001"),
        "label": "Qwen 14B\nA100",
        "parameters_b": 14,
        "gpu": "A100",
    },
]

TASKS = ["nl2code", "spec2code", "nl_spec2code"]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    combined = []
    summaries = []
    task_rows = []
    prompt_hashes = {}

    for config in RUNS:
        run = ROOT / "experiments" / config["folder"]
        results = run / "results"
        summary = json.loads((results / "summary.json").read_text())
        runtime = json.loads((results / "runtime.json").read_text())

        if not summary.get("scored_complete") or summary.get("errors") != 0:
            raise ValueError(f"Incomplete or unscored run: {run.name}")

        with (results / "attempts.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))

        expected = {(problem, task) for problem in ("lc121", "lc217", "lc242") for task in TASKS}
        actual = {(row["problem"], row["task"]) for row in rows}
        if len(rows) != 9 or actual != expected:
            raise ValueError(f"Expected nine distinct pilot tasks: {run.name}")

        for row in rows:
            if row["scored"].lower() != "true":
                raise ValueError(f"Unscored attempt: {row['task_name']}")

            key = (row["problem"], row["task"])
            digest = row["prompt_sha256"]
            if not digest:
                raise ValueError(f"Missing prompt hash: {key}")
            if key in prompt_hashes and prompt_hashes[key] != digest:
                raise ValueError(f"Prompts differ between models: {key}")
            prompt_hashes[key] = digest

            row.update(
                model_id=runtime["model"],
                run_id=run.name,
                gpu=config["gpu"],
                parameters_b=config["parameters_b"],
            )
            combined.append(row)

        passed = sum(float(row["reward"]) == 1 for row in rows)
        syntax = sum(row["category"] == "Syntax Error" for row in rows)

        summaries.append(
            {
                "model": runtime["model"],
                "label": config["label"],
                "gpu": config["gpu"],
                "parameters_b": config["parameters_b"],
                "passed": passed,
                "attempts": len(rows),
                "pass_rate_pct": 100 * passed / len(rows),
                "syntax_error_rate_pct": 100 * syntax / len(rows),
                "mean_generation_seconds": sum(float(row["generation_seconds"]) for row in rows)
                / len(rows),
                "mean_output_tokens": sum(float(row["output_tokens"]) for row in rows) / len(rows),
            }
        )

        for task in TASKS:
            selected = [row for row in rows if row["task"] == task]
            task_rows.append(
                {
                    "model": runtime["model"],
                    "gpu": config["gpu"],
                    "task": task,
                    "attempts": len(selected),
                    "pass_rate_pct": 100
                    * sum(float(row["reward"]) == 1 for row in selected)
                    / len(selected),
                }
            )

    write_csv(OUTPUT / "combined_attempts.csv", combined)
    write_csv(OUTPUT / "model_summary.csv", summaries)
    write_csv(OUTPUT / "task_summary.csv", task_rows)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    metrics = [
        ("pass_rate_pct", "Pass rate (%)"),
        ("syntax_error_rate_pct", "Syntax-error rate (%)"),
        ("mean_generation_seconds", "Mean generation time (seconds)"),
        ("mean_output_tokens", "Mean output tokens"),
    ]

    for ax, (metric, title) in zip(axes.flat, metrics, strict=True):
        values = [row[metric] for row in summaries]
        bars = ax.bar(
            [row["label"] for row in summaries],
            values,
            color=["#2563eb", "#d97706"],
            width=0.55,
        )
        ax.bar_label(bars, fmt="%.1f", padding=4)
        ax.set_title(title)
        ax.set_ylim(0, 115 if metric.endswith("_pct") else max(values) * 1.25)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("VeriContest CodeGen pilot: three problems × three settings")
    fig.text(
        0.5,
        0.015,
        "Different GPUs; timing is not a controlled model-size comparison.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUTPUT / f"model_comparison.{extension}", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    positions = list(range(len(TASKS)))
    for index, config in enumerate(RUNS):
        values = [row["pass_rate_pct"] for row in task_rows if row["gpu"] == config["gpu"]]
        ax.bar(
            [position + (index - 0.5) * 0.36 for position in positions],
            values,
            width=0.36,
            label=config["label"].replace("\n", " / "),
        )

    ax.set_xticks(positions, TASKS)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Pass rate (%)")
    ax.set_title("Pass rate by input setting — three problems per setting")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUTPUT / f"task_comparison.{extension}", dpi=200)
    plt.close(fig)

    for row in summaries:
        print(
            f"{row['model']}: {row['passed']}/{row['attempts']} passed; "
            f"syntax-error rate {row['syntax_error_rate_pct']:.1f}%"
        )
    print("Saved:", OUTPUT)
    return summaries


if __name__ == "__main__":
    analyze()
