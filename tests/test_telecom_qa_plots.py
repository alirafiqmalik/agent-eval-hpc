import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/Telecom-QA-basicRAG/tools/eval/plots.py"
MODEL = "Qwen/Qwen3-4B"
ANCHOR = "Qwen/Qwen3-32B|closed-book"


def write_csv(directory, name, columns, rows):
    with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns.split())
        writer.writerows(rows)


@pytest.mark.parametrize("with_judge", [0, 1, 2])
def test_telecom_plots(tmp_path, with_judge):
    pytest.importorskip("matplotlib")
    report, judge, out = (tmp_path / name for name in ("report", "judge", "out"))
    report.mkdir()
    judge.mkdir()
    closed, rag = (json.dumps([condition, MODEL]) for condition in ("closed-book", "basic-rag"))
    columns = (
        "system detail.benchmark detail.category passed primary_scored accuracy ci_low ci_high"
    )
    rows = [
        (closed, "teleqna", "Lexicon", 1, 2, 0.5, 0.09, 0.91),
        (closed, "teleqna", "Research overview", 3, 8, 0.375, 0.14, 0.69),
        (rag, "teleqna", "Lexicon", 2, 2, 1, 0.34, 1),
        (rag, "teleqna", "Research overview", 5, 8, 0.625, 0.31, 0.86),
    ]
    write_csv(report, "per_category", columns, rows)
    write_csv(report, "scorecard", columns, rows)
    write_csv(
        report, "token_lengths", "system input_tokens_mean output_tokens_mean", [(rag, 200, 20)]
    )
    write_csv(
        report,
        "latency",
        "system kind latency_s_p50 latency_s_p95",
        [(rag, "final", 1.5, 3), (rag, "retrieval", 99, 100)],
    )
    command = [sys.executable, str(SCRIPT), "--report", str(report), "--out", str(out)]
    expected = {"teleqna_accuracy_by_size.png", "tokens_latency.png", "summary.csv", "summary.md"}
    if with_judge:
        book_id, rag_id = f"{MODEL}|closed-book", f"{MODEL}|basic-rag"
        write_csv(
            judge,
            "pairs",
            "item system_a system_b winner position_consistent",
            [
                (1, book_id, rag_id, "b", True),
                (2, rag_id, book_id, "tie", False),
                (1, ANCHOR, rag_id, "a", True),
                (2, rag_id, ANCHOR, "tie", False),
            ],
        )
        write_csv(judge, "pointwise", "item system score", [(1, rag_id, 2), (2, rag_id, 5)])
        command.extend(("--judge", str(judge)))
        expected.add("deepspecs_judge.png")
    if with_judge == 2:
        incremental = tmp_path / "incremental"
        incremental.mkdir()
        new = f"{MODEL}|deepspecs"
        write_csv(
            incremental,
            "pairs",
            "item system_a system_b winner position_consistent",
            [(1, new, book_id, "a", True), (1, rag_id, new, "tie", True)],
        )
        write_csv(incremental, "pointwise", "item system score", [(1, new, 4)])
        command.append(str(incremental))
    subprocess.run(command, check=True)
    assert {path.name for path in out.iterdir()} == expected
    for path in out.glob("*.png"):
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with (out / "summary.csv").open(encoding="utf-8", newline="") as file:
        summary = {(row["model"], row["condition"]): row for row in csv.DictReader(file)}
    assert len(summary) == (13 if with_judge == 2 else 12)
    row = summary[MODEL, "basic-rag"]
    assert float(row["teleqna_accuracy"]) == 0.7
    assert float(row["teleqna_ci_low"]) == pytest.approx(0.397, abs=0.001)
    assert float(row["teleqna_ci_high"]) == pytest.approx(0.892, abs=0.001)
    assert float(row["teleqna_accuracy_Lexicon"]) == 1
    assert float(row["teleqna_gain_pp"]) == pytest.approx(30)
    assert float(row["input_tokens_mean"]) == 200
    assert float(row["output_tokens_mean"]) == 20
    assert float(row["latency_s_p50"]) == 1.5
    assert row["deepspecs_win_vs_closed_book"] == ("0.75" if with_judge else "")
    assert row["deepspecs_win_vs_anchor"] == ("0.25" if with_judge else "")
    assert row["deepspecs_mean_pointwise"] == ("3.5" if with_judge else "")
    if with_judge == 2:
        row = summary[MODEL, "deepspecs"]
        assert row["deepspecs_win_vs_closed_book"] == "1.0"
        assert row["deepspecs_win_vs_basic_rag"] == "0.5"
        assert row["deepspecs_mean_pointwise"] == "4.0"
    assert summary["Qwen/Qwen3-32B", "closed-book"]["deepspecs_win_vs_anchor"] == ""
    markdown = (out / "summary.md").read_text(encoding="utf-8")
    assert "70.0% [39.7%, 89.2%]" in markdown
    assert "30.00" in markdown
    assert ("| deepspecs |" in markdown) == (with_judge == 2)
