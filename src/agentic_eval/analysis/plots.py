from contextlib import contextmanager
from pathlib import Path

from .collect import timestamp
from .stats import group_by

PLOT_FILES = (
    "accuracy_ci.png",
    "win_rate_heatmap.png",
    "token_length_ecdf.png",
    "latency_ecdf.png",
    "phase_timing.png",
    "gpu_timeline.png",
    "accuracy_vs_tokens.png",
)
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")


def ecdf(ax, series: dict, xlabel: str) -> None:
    for i, (label, values) in enumerate(series.items()):
        ordered = sorted(value for value in values if value is not None)
        if ordered:
            ax.step(
                [ordered[0], *ordered],
                [i / len(ordered) for i in range(len(ordered) + 1)],
                where="post",
                label=label,
                color=COLORS[i % len(COLORS)],
            )
    ax.set(xlabel=xlabel, ylabel="Cumulative fraction", ylim=(0, 1.02))
    if ax.lines:
        ax.legend(fontsize=8)


def plot_report(
    out: Path,
    systems: dict,
    scorecard: list[dict],
    calls: list[dict],
    pairwise: list[dict],
    phases: list[dict],
    gpu: list[dict],
) -> tuple[list[str], str | None]:
    try:
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        for filename in PLOT_FILES:
            (out / filename).unlink(missing_ok=True)
        return [], "Plots skipped. Install matplotlib with the plots dependency group."

    @contextmanager
    def chart(filename, title, figsize=(8, 4.5)):
        with matplotlib.rc_context(
            {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
        ):
            figure = Figure(figsize=figsize, layout="constrained")
            FigureCanvasAgg(figure)
            ax = figure.subplots()
            ax.set_title(title, loc="left", fontweight="bold")
            yield ax
            if not ax.has_data():
                ax.text(
                    0.5, 0.5, "No data available", ha="center", va="center", transform=ax.transAxes
                )
                ax.set_xticks([])
                ax.set_yticks([])
            figure.savefig(out / filename, dpi=140)

    with chart(
        PLOT_FILES[0],
        "Primary score and 95% confidence interval",
        (8, max(4, 0.42 * len(scorecard) + 1.5)),
    ) as ax:
        for i, row in enumerate(scorecard):
            if (value := row["mean_score"]) is None:
                continue
            ax.hlines(i, row["ci_low"], row["ci_high"], color=COLORS[0])
            ax.scatter(value, i, color=COLORS[0], zorder=3)
        ax.set_yticks(range(len(scorecard)), [row["system"] for row in scorecard])
        ax.invert_yaxis()
        ax.set_xlabel("Mean primary reward")

    with chart(PLOT_FILES[1], "Pairwise win rate with half credit for ties") as ax:
        compared = sorted({row[key] for row in pairwise for key in ("system_a", "system_b")})
        if any(row["n"] for row in pairwise):
            rates = {(row["system_a"], row["system_b"]): row for row in pairwise if row["n"]}
            matrix = [
                [rates.get((a, b), {}).get("win_rate", float("nan")) for b in compared]
                for a in compared
            ]
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="RdBu", aspect="auto")
            ax.figure.colorbar(image, ax=ax, label="Row system win rate")
            for i, a in enumerate(compared):
                for j, b in enumerate(compared):
                    if (row := rates.get((a, b))) is not None:
                        rate = row["win_rate"]
                        ax.text(
                            j,
                            i,
                            f"{rate:.0%}\n(n={row['n']})",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="white" if abs(rate - 0.5) > 0.32 else "black",
                        )
            ax.set_xticks(range(len(compared)), compared, rotation=30, ha="right")
            ax.set_yticks(range(len(compared)), compared)

    with chart(PLOT_FILES[2], "Trial token length") as ax:
        ecdf(
            ax,
            {name: [row["total_tokens"] for row in rows] for name, rows in systems.items()},
            "Input + output tokens",
        )
    with chart(PLOT_FILES[3], "Model call latency") as ax:
        series = {}
        for name, rows in group_by(calls, lambda row: row["system"]).items():
            series[f"{name} latency"] = [row["latency_s"] for row in rows]
            series[f"{name} TTFT"] = [row["ttft_s"] for row in rows]
        ecdf(ax, series, "Seconds")

    with chart(
        PLOT_FILES[4], "Median trial phase duration", (8, max(4, 0.55 * len(phases) + 1.5))
    ) as ax:
        names = ("environment_setup", "agent_setup", "agent_execution", "verifier")
        for j, name in enumerate(names):
            for i, row in enumerate(phases):
                if (value := row[f"{name}_s_p50"]) is not None:
                    ax.barh(
                        i + (j - 1.5) * 0.18,
                        value,
                        height=0.17,
                        color=COLORS[j],
                        label=name.replace("_", " "),
                    )
        ax.set_yticks(range(len(phases)), [row["system"] for row in phases])
        ax.invert_yaxis()
        ax.set_xlabel("Seconds")
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            legend = dict(zip(labels, handles, strict=True))
            ax.legend(legend.values(), legend, fontsize=8)

    with chart(PLOT_FILES[5], "GPU utilization over time") as ax:
        for i, (allocation, rows) in enumerate(
            group_by(gpu, lambda row: row["allocation_id"]).items(), 1
        ):
            origin = min(timestamp(row["time"]) for row in rows)
            for j, (gpu_index, device) in enumerate(
                group_by(rows, lambda row: row["gpu_index"]).items()
            ):
                if any(row["util_pct"] is not None for row in device):
                    samples = sorted(
                        (timestamp(row["time"]), row["util_pct"])
                        for row in device
                        if row["util_pct"] is not None
                    )
                    ax.plot(
                        [(t - origin).total_seconds() / 60 for t, _ in samples],
                        [util for _, util in samples],
                        color=COLORS[(i + j - 1) % len(COLORS)],
                        label=f"{i}. {Path(allocation).name}, GPU {gpu_index}",
                        linewidth=1,
                    )
        ax.set(
            xlabel="Minutes since first allocation sample", ylabel="Utilization (%)", ylim=(0, 100)
        )
        if ax.lines:
            ax.legend(fontsize=8)

    with chart(PLOT_FILES[6], "Accuracy vs. mean trial tokens") as ax:
        for i, row in enumerate(scorecard):
            if row["accuracy"] is not None and row["total_tokens_mean"] is not None:
                ax.scatter(
                    row["total_tokens_mean"],
                    row["accuracy"],
                    color=COLORS[i % len(COLORS)],
                    label=row["system"],
                )
        ax.set(xlabel="Mean input + output tokens", ylabel="Accuracy", ylim=(0, 1.05))
        if ax.collections:
            ax.legend(fontsize=8)
    return list(PLOT_FILES), None
