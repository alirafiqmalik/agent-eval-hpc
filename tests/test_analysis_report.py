import csv
import json
import sys
import tarfile
from pathlib import Path

import pytest

from agentic_eval.analysis.rows import PairOutcome
from agentic_eval.analysis.stats import (
    coverage,
    holm,
    mcnemar_exact,
    paired_bootstrap_ci,
    wilson,
    win_summary,
)
from agentic_eval.cli import main


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def trial(run, agent, task, rewards, trajectory=None):
    directory = run / "logs" / "job" / f"{agent}-{task}"
    dump(
        directory / "result.json",
        {
            "task_name": task,
            "trial_name": directory.name,
            "source": "datasets-0",
            "config": {"agent": {"name": agent, "model_name": "model"}, "attempt": 0},
            "agent_result": {
                "n_input_tokens": 0,
                "n_output_tokens": 0,
                "n_cache_tokens": 0,
                "metadata": {"router": {"k": 3}},
            },
            "verifier_result": {"rewards": rewards} if rewards is not None else None,
            "exception_info": {"exception_type": "Timeout"} if rewards is None else None,
            "started_at": "2026-01-01T00:00:00Z",
            "finished_at": "2026-01-01T00:01:00Z",
            "agent_execution": {
                "started_at": "2026-01-01T00:00:00Z",
                "finished_at": "2026-01-01T00:00:30Z",
            },
        },
    )
    dump(directory / "verifier" / "details.json", {"benchmark": "qa", "category": "radio"})
    if trajectory is not None:
        dump(directory / "agent" / "trajectory.json", trajectory)


def test_report_on_harbor_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    run = tmp_path / "run"
    out = tmp_path / "report"
    trajectory = {
        "steps": [
            {"source": "user", "step_id": 1},
            {
                "source": "agent",
                "step_id": 2,
                "metrics": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "cached_tokens": 0,
                    "extra": {"thoughts_tokens": 2, "latency_s": 2, "ttft_s": 0.3, "kind": "chat"},
                },
            },
        ]
    }
    trial(run, "a", "won", {"reward": 1}, trajectory)
    trial(run, "b", "won", {"reward": 0})
    trial(run, "a", "tied", {"reward": 0})
    trial(run, "b", "tied", {"reward": 0})
    trial(run, "a", "unscored", None)
    trial(run, "a", "open", {"answered": 1})
    dump(run / "logs" / "job" / "result.json", {"stats": {}})
    broken = run / "logs" / "job" / "broken" / "result.json"
    broken.parent.mkdir()
    broken.write_text("{")
    controller = run / "evaluation" / ".controller"
    dump(controller / "hardware-1.json", {"job_id": "123", "attempt": 1, "gpus": [{}]})
    (controller / "gpu-samples-1.csv").write_text(
        "timestamp, index, uuid, utilization.gpu [%], memory.used [MiB], power.draw [W]\n"
        "2026/01/01 00:00:00.000, 0, GPU-1, 42 %, 128 MiB, 230 W\n"
    )
    expected = tmp_path / "items.txt"
    expected.write_text("qa/won\nqa/tied\nqa/unscored\nqa/open\nqa/unseen\n")
    assert (
        main(
            [
                "report",
                str(run),
                "--out",
                str(out),
                "--group",
                "detail.category",
                "--expected-items",
                str(expected),
                "--baseline",
                '["b","model"]',
            ]
        )
        == 0
    )
    assert str(out / "report.md") in capsys.readouterr().out
    summary = json.loads((out / "report.json").read_text())
    assert summary["job_results_skipped"] == summary["malformed_results_skipped"] == 1
    assert "Plots skipped" in summary["plot_note"]
    assert summary["tables"]["vllm_metrics"] == "vllm_metrics.csv"
    assert csv_rows(out / "vllm_metrics.csv") == []
    assert all((out / name).is_file() for name in summary["tables"].values())
    a = next(row for row in summary["overall"] if row["system"] == '["a","model"]')
    assert (a["n"], a["scored"], a["primary_scored"], a["passed"], a["errors"]) == (4, 3, 2, 1, 1)
    assert a["accuracy"] == 0.5
    assert a["accuracy_all_trials"] == pytest.approx(1 / 3)
    assert a["missing_items"] == ["qa/unscored", "qa/unseen"]
    rows = {row["trial_name"]: row for row in csv_rows(out / "trials.csv")}
    assert rows["b-won"]["input_tokens"] == rows["b-won"]["output_tokens"] == ""
    assert rows["a-won"]["input_tokens"] == "10"
    assert rows["a-won"]["cache_tokens"] == "0"
    assert rows["a-won"]["meta.router.k"] == "3"
    assert rows["a-open"]["scored"] == "True"
    assert rows["a-open"]["reward.answered"] == "1.0"
    assert rows["a-open"]["score"] == ""
    [call] = csv_rows(out / "calls.csv")
    assert call["reasoning_tokens"] == "2"
    assert call["latency_s"] == "2.0"
    [sample] = csv_rows(out / "gpu_samples.csv")
    assert sample["util_pct"] == "42.0"
    assert sample["allocation_id"] == csv_rows(out / "allocations.csv")[0]["allocation_id"]
    [pair] = csv_rows(out / "vs_baseline.csv")
    assert (pair["wins"], pair["ties"], pair["losses"], pair["n"]) == ("1", "1", "0", "2")
    assert float(pair["win_rate"]) == 0.75
    assert float(pair["mean_difference"]) == 0.5


def test_judge_csv_uses_requested_orientation(tmp_path):
    run = tmp_path / "run"
    out = tmp_path / "report"
    trial(run, "a", "open", {"answered": 1})
    trial(run, "b", "open", {"answered": 1})
    path = tmp_path / "judge.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("item", "system_a", "system_b", "winner"))
        writer.writerow(("qa/open", '["b","model"]', '["a","model"]', "b"))
    assert main(["report", str(run), "--out", str(out), "--pairs", str(path)]) == 0
    pairs = {row["system_a"]: row for row in csv_rows(out / "pairwise.csv")}
    assert pairs['["a","model"]']["win_rate"] == "1.0"
    assert pairs['["b","model"]']["win_rate"] == "0.0"


def test_paired_statistics():
    pairs = [
        PairOutcome(str(i), "A", "B", result) for i, result in enumerate(["a", "a", "b", "tie"])
    ]
    result = win_summary(pairs)
    assert result["win_rate"] == 0.625
    assert result["decisive_rate"] == pytest.approx(2 / 3)
    assert result["win_ci_low"] <= result["win_rate"] <= result["win_ci_high"]
    assert win_summary(pairs[-1:])["decisive_rate"] is None
    assert paired_bootstrap_ci([2, 3], [1, 2]) == (1, 1)
    assert mcnemar_exact(0, 0) == 1
    assert mcnemar_exact(5, 0) == 0.0625
    assert mcnemar_exact(8, 2) == 0.109375


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.05, 0.01, 0.04, 0.3], [0.12, 0.04, 0.12, 0.30]),
        ([0.9, 0.4, 0.4], [1.0, 1.0, 1.0]),
        ([], []),
    ],
)
def test_holm_preserves_order_and_cumulative_maximum(values, expected):
    assert holm(values) == pytest.approx(expected)


def test_wilson_and_coverage():
    assert wilson(0, 0) == (None, None)
    assert wilson(0, 10) == pytest.approx((0, 0.2775328))
    assert wilson(10, 10) == pytest.approx((0.7224672, 1))
    assert wilson(5, 10) == pytest.approx((0.2365931, 0.7634069))
    assert coverage(["a", "a", "unexpected"], ["a", "b"]) == {
        "scored_cells": 1,
        "expected_cells": 2,
        "missing_items": ["b"],
    }


def test_dedupe_keeps_one_scored_trial_per_system_and_item(tmp_path):
    first, rerun = tmp_path / "first", tmp_path / "rerun"
    trial(first, "rag", "q1", {"reward": 1})
    trial(first, "rag", "q2", None)
    trial(rerun, "rag", "q1", {"reward": 0})
    trial(rerun, "rag", "q2", {"reward": 1})
    out = tmp_path / "report"
    assert main(["report", str(first), str(rerun), "--out", str(out), "--dedupe"]) == 0
    row = csv_rows(out / "scorecard.csv")[0]
    assert (row["n"], row["scored"], row["passed"]) == ("2", "2", "2")
    out_all = tmp_path / "report-all"
    assert main(["report", str(first), str(rerun), "--out", str(out_all)]) == 0
    assert csv_rows(out_all / "scorecard.csv")[0]["n"] == "4"


def test_archive_only_report_matches_unpacked_tables(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    run = tmp_path / "run"
    trajectory = {"steps": [{"step_id": 1, "metrics": {"prompt_tokens": 10}}]}
    trial(run, "agent", "passed", {"reward": 1}, trajectory)
    trial(run, "agent", "failed", {"reward": 0}, trajectory)
    (run / "logs/job/agent-passed/task.toml").write_text('[metadata]\nvariant = "fixture"\n')
    dump(run / "logs/job/result.json", {"stats": {}})
    dump(run / "logs/job/lock.json", {})
    metrics = run / "logs/vllm-metrics"
    metrics.mkdir()
    (metrics / "start.prom").write_text(
        "# TYPE vllm:request_success_total counter\n"
        'vllm:request_success_total{model_name="a model",finished_reason="stop"} 2\n'
        "vllm:prompt_tokens_total 20.0\n"
        "vllm:generation_tokens_total 6\n"
        "vllm:prefix_cache_hits_total 4\n"
        "vllm:e2e_request_latency_seconds_sum 1.0\n"
        "vllm:e2e_request_latency_seconds_count 2\n"
        "vllm:request_queue_time_seconds_sum 0.25\n"
        "vllm:request_prefill_time_seconds_count 2\n"
        "vllm:request_decode_time_seconds_count 2\n"
        "vllm:time_to_first_token_seconds_count 2\n"
        "vllm:request_inference_time_seconds_count 2\n"
    )
    (metrics / "end.prom").write_text(
        'vllm:request_success_total{model_name="a model",finished_reason="stop"} 5\n'
        'vllm:request_success_total{model_name="a model",finished_reason="length"} 1\n'
        "vllm:prompt_tokens_total 60.0\n"
        "vllm:generation_tokens_total 18\n"
        "vllm:prefix_cache_hits_total 12\n"
        "vllm:e2e_request_latency_seconds_sum 5.5\n"
        "vllm:e2e_request_latency_seconds_count 6\n"
        'vllm:e2e_request_latency_seconds_bucket{le="+Inf"} 6\n'
        "vllm:request_queue_time_seconds_sum 0.75\n"
        "vllm:request_prefill_time_seconds_count 6\n"
        "vllm:request_decode_time_seconds_count 6\n"
        "vllm:time_to_first_token_seconds_count 6\n"
        "vllm:request_inference_time_seconds_count 6\n"
    )
    unpacked, archived = (tmp_path / name for name in ("unpacked", "archived"))
    assert main(["report", str(run), "--out", str(unpacked)]) == 0

    evaluation = run / "evaluation"
    evaluation.mkdir()
    with tarfile.open(evaluation / "harbor-jobs.tar.gz", "w:gz") as bundle:
        # Interleave the trials' files to exercise grouping independently of tar order.
        files = sorted(run.rglob("*.json"), key=lambda path: path.name)
        files.extend(run.rglob("*.toml"))
        files.extend(metrics.glob("*.prom"))
        for path in files:
            bundle.add(path, arcname=path.relative_to(run))
    assert main(["report", str(run), "--out", str(archived), "--from-archive"]) == 0
    assert (unpacked / "trials.csv").read_bytes() == (archived / "trials.csv").read_bytes()
    (run / "logs").rename(tmp_path / "original-logs")
    assert main(["report", str(run), "--out", str(archived)]) == 0
    for name in ("trials.csv", "calls.csv", "scorecard.csv", "report.json", "vllm_metrics.csv"):
        assert (unpacked / name).read_bytes() == (archived / name).read_bytes()
    assert not (run / "logs").exists()

    [row] = csv_rows(archived / "vllm_metrics.csv")
    assert row["run_dir"] == str(run)
    assert row["request_count"] == "4.0"
    assert row["prompt_tokens"] == "40.0"
    assert row["generation_tokens"] == "12.0"
    assert row["prefix_cache_hits"] == "8.0"
    assert row["prefix_cache_queries"] == ""
    assert row["e2e_seconds_sum"] == "4.5"
    assert row["queue_seconds_sum"] == "0.5"
    assert row["queue_seconds_count"] == ""
    for phase in ("e2e", "prefill", "decode", "ttft", "inference"):
        assert row[f"{phase}_seconds_count"] == "4.0"
