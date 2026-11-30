import hashlib
import json
import os
import runpy
import subprocess
import sys
import tarfile

from test_analysis_report import csv_rows, dump
from test_telco_rag_index import TOOLS

from agentic_eval.cli import main

ITEMS = ("deepspecs-000", "deepspecs-001", "deepspecs-002")
MODEL = "Synthetic/model"
ANCHOR = "Qwen/Qwen3-32B"
CONDITIONS = ("closed-book", "basic-rag", "telco-rag")


def make_synthetic_round(root, private):
    run = root / "qa"
    (private / "offline").mkdir(parents=True)
    rows = [{"id": item, "question": "What link?", "reference": "The blue link."} for item in ITEMS]
    (private / "offline/deepspecs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    for item, groups in (
        (ITEMS[0], {MODEL: CONDITIONS, ANCHOR: ("closed-book",)}),
        (ITEMS[1], {MODEL: ("closed-book", "basic-rag"), ANCHOR: ("closed-book",)}),
    ):
        for model, conditions in groups.items():
            for condition in conditions:
                trial = run / "logs" / "job" / f"{item}-{model.replace('/', '-')}-{condition}"
                dump(
                    trial / "result.json",
                    {
                        "config": {"agent": {"model_name": model}},
                        "agent_info": {"name": condition},
                        "task_name": item,
                        "trial_name": trial.name,
                    },
                )
                dump(trial / "agent/answer.json", {"text": "The blue link. ```"})
                dump(trial / "verifier/details.json", {"id": item, "benchmark": "deepspecs"})
    round_path = private / "judge/round1"
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "judge/make_tasks.py"),
            str(run),
            "--round",
            "round1",
            "--private-dir",
            str(private),
        ],
        check=True,
    )
    return run, round_path


def oracle(task, logs):
    subprocess.run(
        [str(task / "solution/solve.sh")],
        env={**os.environ, "TELECOM_LOGS_DIR": str(logs)},
        check=True,
    )
    grader(task, logs)
    assert json.loads((logs / "verifier/reward.json").read_text()) == {"reward": 1.0}


def grader(task, logs):
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(task / "tests/grade.py"),
            "--logs",
            str(logs),
            "--tests",
            str(task / "tests"),
        ],
        check=True,
    )


def test_frozen_rubrics_flow_through_judge_tasks_and_export(tmp_path):
    private = tmp_path / "private"
    run, _ = make_synthetic_round(tmp_path, private)
    rubrics = tmp_path / "rubrics.jsonl"
    reference_sha = hashlib.sha256(
        json.dumps(["What link?", "The blue link."]).encode()
    ).hexdigest()
    rubrics.write_text(
        "".join(
            json.dumps(
                {
                    "id": item,
                    "question_reference_sha256": reference_sha,
                    "rubric": {
                        "total_points": 5,
                        "criteria": [{"description": "Name the blue link", "points": 5}],
                    },
                }
            )
            + "\n"
            for item in ITEMS
        )
    )
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "judge/make_tasks.py"),
            str(run),
            "--round",
            "paper",
            "--private-dir",
            str(private),
            "--full-round",
            "--rubrics",
            str(rubrics),
        ],
        check=True,
    )
    task = private / "judge/paper" / ITEMS[0]
    payload = json.loads((task / "instruction.md").read_text().splitlines()[1])
    assert payload["rubric"]["criteria"] == [{"description": "Name the blue link", "points": 5}]
    judge_run = tmp_path / "judge"
    logs = judge_run / "logs/job" / ITEMS[0]
    oracle(task, logs)
    dump(logs / "result.json", {"task_name": ITEMS[0]})
    out = tmp_path / "paper-results"
    subprocess.run(
        [sys.executable, str(TOOLS / "judge/outcomes.py"), str(judge_run), "--out", str(out)],
        check=True,
    )
    summary = json.loads((out / "judge-summary.json").read_text())
    assert summary["pointwise_protocol"] == "question_specific_rubric"
    assert summary["systems"][f"{MODEL}|basic-rag"]["pointwise_mean"] == 5
    assert len(csv_rows(out / "pairs.csv")) == 6


def test_generated_tasks_oracle_outcomes_and_report(tmp_path, monkeypatch):
    run, round_path = make_synthetic_round(tmp_path, tmp_path / "private")
    task = round_path / ITEMS[0]
    instruction = (task / "instruction.md").read_text()
    assert instruction.count("```") == 2
    assert MODEL not in instruction and ANCHOR not in instruction
    payload = json.loads(instruction.splitlines()[1])
    assert all(set(candidate) == {"label", "text"} for candidate in payload["candidates"])
    assert payload["candidates"][0]["text"].endswith("```")
    expected = json.loads((task / "tests/expected.json").read_text())
    assert set(expected["systems"]) == {"c01", "c02", "c03", "c04"}
    pairs = {frozenset(expected["systems"][c] for c in pair) for pair in payload["comparisons"]}
    assert len(pairs) == 6
    assert frozenset((f"{MODEL}|basic-rag", f"{MODEL}|telco-rag")) in pairs
    assert sum(f"{ANCHOR}|closed-book" in pair for pair in pairs) == 3
    manifest = json.loads((round_path / "manifest.json").read_text())
    assert manifest["tasks"] == 2
    assert manifest["missing_by_system"][f"{MODEL}|telco-rag"] == 2
    assert manifest["missing_by_item"][ITEMS[1]] == [
        f"{ANCHOR}|basic-rag",
        f"{ANCHOR}|telco-rag",
        f"{MODEL}|telco-rag",
    ]

    judge_run = tmp_path / "judge-run"
    for directory in sorted(round_path.glob("deepspecs-*")):
        oracle(directory, judge_run / "logs/job" / directory.name)
        # Every Harbor trial directory has a result.json; the run reader keys on it.
        dump(judge_run / "logs/job" / directory.name / "result.json", {"task_name": directory.name})

    logs = judge_run / "logs/job" / ITEMS[0]
    path = logs / "agent/judgments.json"
    judgments = json.loads(path.read_text())
    judgments["pairs"][1]["verdict"] = "A"
    judgments["pairs"][3]["verdict"] = None
    judgments["pointwise"][0]["score"] = True
    dump(path, judgments)
    grader(task, logs)
    assert json.loads((logs / "verifier/reward.json").read_text())["reward"] == 14 / 16

    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "judge/outcomes.py"),
            str(judge_run),
            "--out",
            str(out),
        ],
        check=True,
    )
    rows = csv_rows(out / "pairs.csv")
    assert len(rows) == 9
    assert {row["position_consistent"] for row in rows if row["winner"] == "tie"} == {"False", ""}
    assert len(csv_rows(out / "pointwise.csv")) == 6
    summary = json.loads((out / "judge-summary.json").read_text())
    assert summary["position_consistency_rate"] == 7 / 8
    assert summary["parse_failures"] == {"pairwise": 1, "pointwise": 1}
    assert summary["systems"][f"{MODEL}|basic-rag"]["vs_anchor"]["win_rate"] is not None

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    report = tmp_path / "report"
    assert (
        main(
            [
                "report",
                str(run),
                "--out",
                str(report),
                "--pairs",
                str(out / "pairs.csv"),
                "--baseline",
                f"{ANCHOR}|closed-book",
            ]
        )
        == 0
    )
    report_pairs = csv_rows(report / "vs_baseline.csv")
    assert len(report_pairs) == 3
    assert {row["system_b"] for row in report_pairs} == {f'["closed-book","{ANCHOR}"]'}


def test_make_tasks_matches_archive_only_run(tmp_path):
    private = tmp_path / "private"
    run, unpacked = make_synthetic_round(tmp_path, private)
    evaluation = run / "evaluation"
    evaluation.mkdir()
    with tarfile.open(evaluation / "harbor-jobs.tar.gz", "w:gz") as bundle:
        bundle.add(run / "logs", arcname="./logs")
    (run / "logs").rename(tmp_path / "original-logs")
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "judge/make_tasks.py"),
            str(run),
            "--round",
            "archive",
            "--private-dir",
            str(private),
        ],
        check=True,
    )
    archived = private / "judge/archive"
    assert {
        p.relative_to(unpacked): p.read_bytes() for p in unpacked.rglob("*") if p.is_file()
    } == {p.relative_to(archived): p.read_bytes() for p in archived.rglob("*") if p.is_file()}
    assert not (run / "logs").exists()


def test_make_tasks_keeps_the_first_answer_from_reruns(tmp_path):
    private = tmp_path / "private"
    run, first_round = make_synthetic_round(tmp_path, private)
    rerun = tmp_path / "rerun"
    trial = rerun / "logs" / "job" / "repeat"
    dump(
        trial / "result.json",
        {
            "config": {"agent": {"model_name": MODEL}},
            "agent_info": {"name": "closed-book"},
            "task_name": ITEMS[0],
            "trial_name": trial.name,
        },
    )
    dump(trial / "agent/answer.json", {"text": "A different rerun answer."})
    dump(trial / "verifier/details.json", {"id": ITEMS[0], "benchmark": "deepspecs"})
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "judge/make_tasks.py"),
            str(run),
            str(rerun),
            "--round",
            "merged",
            "--private-dir",
            str(private),
        ],
        check=True,
    )
    merged = private / "judge/merged"
    manifest = json.loads((merged / "manifest.json").read_text())
    assert manifest["duplicate_answers_ignored"] == {f"{MODEL}|closed-book": 1}
    assert (merged / ITEMS[0] / "instruction.md").read_text() == (
        first_round / ITEMS[0] / "instruction.md"
    ).read_text()


def test_incremental_judge_round_scores_only_new_conditions(tmp_path):
    private = tmp_path / "private"
    run, _ = make_synthetic_round(tmp_path, private)
    new_run = tmp_path / "new"
    for model, condition in ((MODEL, "deepspecs"), (ANCHOR, "other-rag")):
        trial = new_run / "logs/job" / condition
        dump(
            trial / "result.json",
            {"config": {"agent": {"model_name": model}}, "agent_info": {"name": condition}},
        )
        dump(trial / "agent/answer.json", {"text": "The new answer."})
        dump(trial / "verifier/details.json", {"id": ITEMS[0], "benchmark": "deepspecs"})

    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "judge/make_tasks.py"),
            str(run),
            str(new_run),
            "--round",
            "incremental",
            "--private-dir",
            str(private),
            "--new-condition",
            "deepspecs",
            "--new-condition",
            "other-rag",
        ],
        check=True,
    )
    round_path = private / "judge/incremental"
    assert [path.name for path in round_path.iterdir() if path.is_dir()] == [ITEMS[0]]
    expected = json.loads((round_path / ITEMS[0] / "tests/expected.json").read_text())
    labels = expected["systems"]
    new = f"{MODEL}|deepspecs"
    second = f"{ANCHOR}|other-rag"
    anchor = f"{ANCHOR}|closed-book"
    assert {labels[label] for label in expected["pointwise"]} == {new, second}
    assert {frozenset(labels[label] for label in pair) for pair in expected["comparisons"]} == {
        frozenset((new, f"{MODEL}|closed-book")),
        frozenset((new, f"{MODEL}|basic-rag")),
        frozenset((new, anchor)),
        frozenset((second, anchor)),
    }
    assert f"{MODEL}|telco-rag" not in labels.values()
    oracle(round_path / ITEMS[0], tmp_path / "incremental-oracle")


def test_full_judge_round_and_repeat_list(tmp_path):
    private = tmp_path / "private"
    run, _ = make_synthetic_round(tmp_path, private)
    for result in run.rglob("result.json"):
        data = json.loads(result.read_text())
        if data["config"]["agent"]["model_name"] == MODEL:
            data["config"]["agent"]["model_name"] = "Qwen/Qwen3-14B"
            dump(result, data)
    trial = run / "logs/job/extra"
    dump(
        trial / "result.json",
        {
            "config": {"agent": {"model_name": "Qwen/Qwen3-14B"}},
            "agent_info": {"name": "deepspecs"},
        },
    )
    dump(trial / "agent/answer.json", {"text": "The new answer."})
    dump(trial / "verifier/details.json", {"id": ITEMS[0], "benchmark": "deepspecs"})

    lists = []
    for name in ("full", "full-again"):
        subprocess.run(
            [
                sys.executable,
                str(TOOLS / "judge/make_tasks.py"),
                str(run),
                "--private-dir",
                str(private),
                "--round",
                name,
                "--full-round",
                "--repeat-fraction",
                "0.5",
                "--repeat-seed",
                "17",
            ],
            check=True,
        )
        lists.append((private / "judge" / name / "repeat-tasks.txt").read_text().splitlines())
    assert lists[0] == lists[1]
    assert len(lists[0]) == 1 and lists[0][0] in ITEMS[:2]

    task = private / "judge/full" / ITEMS[0]
    expected = json.loads((task / "tests/expected.json").read_text())
    labels = expected["systems"]
    assert len(expected["pointwise"]) == len(labels) == 5
    systems = {f"Qwen/Qwen3-14B|{condition}" for condition in (*CONDITIONS, "deepspecs")}
    anchor = f"{ANCHOR}|closed-book"
    assert set(labels.values()) == systems | {anchor}
    assert {frozenset(labels[label] for label in pair) for pair in expected["comparisons"]} == {
        frozenset((a, b)) for a in systems for b in systems | {anchor} if a != b
    }
    instruction = (task / "instruction.md").read_text()
    assert "Qwen/" not in instruction and "deepspecs|" not in instruction

    judge_run = tmp_path / "judge-run"
    logs = judge_run / "logs/job" / ITEMS[0]
    oracle(task, logs)
    dump(logs / "result.json", {"task_name": ITEMS[0]})
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(TOOLS / "judge/outcomes.py"), str(judge_run), "--out", str(out)],
        check=True,
    )
    assert len(csv_rows(out / "pairs.csv")) == 10
    assert len(csv_rows(out / "pointwise.csv")) == 5

    plots = runpy.run_path(str(TOOLS / "eval/plots.py"))
    own_closed, own_basic, anchor_rates, pointwise = plots["read_judge"](out)
    extra = (14, "deepspecs")
    assert [series[extra][0] for series in (own_closed, own_basic, anchor_rates)] == [0, 0, 1]
    assert pointwise[extra][0] == 5
