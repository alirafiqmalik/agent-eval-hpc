import io
import json
import os
import re
import tarfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from agentic_eval.analysis.collect import read_gpu
from agentic_eval.analysis.rows import Collection
from agentic_eval.cli import main
from agentic_eval.waves import commands, index
from agentic_eval.waves.config import load_config
from agentic_eval.waves.coverage import (
    Chunk,
    Coverage,
    active_phase,
    attribute,
    phase_coverage,
    view,
)
from agentic_eval.waves.index import iter_rows, run_allocation, update_index
from agentic_eval.waves.inflight import submitted_runs
from agentic_eval.waves.plan import build_plan, load_plan, stratified_order, write_plan
from agentic_eval.waves.reconcile import measured_rates, reconcile
from runners.interface import ExecutionNotFoundError

GPU_A = {
    "id": "a",
    "gpu_count": 1,
    "gpu_name": "GPU A",
    "gpu_memory_mb": 1000,
    "allocated_cpus": 2,
    "allocated_memory_mb": 1024,
}
GPU_B = {**GPU_A, "id": "b", "gpu_name": "GPU B", "gpu_memory_mb": 2000}
SERVER = {"port": 8000, "context_length": 1024, "command": "serve {model} {port} {context_length}"}
ONE, TWO = "demo.agent:One", "demo.agent:Two"
CONNECTIONS = "src/runners/unityhpc/connections"
RECEIPT = "results/submit-args.json"
# Twelve alpha tasks in three strata of 6, 4, and 2; six beta tasks in two lists.
KINDS = ["x"] * 6 + ["y"] * 4 + ["z"] * 2


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value)
    path.write_text(text)


def task(folder: Path, kind: str) -> None:
    (folder / "environment").mkdir(parents=True)
    dump(folder / "instruction.md", "question\n")
    dump(folder / "task.toml", f'version = "1.0"\n[metadata]\nkind = "{kind}"\n')
    dump(folder / "tests/expected.json", {"kind": kind})


@pytest.fixture
def config_path(tmp_path, monkeypatch):
    for name in ("EVAL_JOB_CONFIG", "EVAL_AGENT_CONFIG", "EVAL_RUNNER_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("EVAL_SHARD", raising=False)
    monkeypatch.delenv("EVAL_TASK_LIST", raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").touch()
    experiment = root / "experiments/demo"
    for number, kind in enumerate(KINDS):
        task(experiment / f"tasks/alpha/alpha-{number:02}", kind)
    for number in range(6):
        task(experiment / f"tasks/beta/beta-{number}", "b")
    for name in ("alpha", "beta"):
        dump(
            experiment / f"job-{name}.yaml",
            yaml.safe_dump(
                {
                    "job_name": name,
                    "agents": [{"import_path": ONE, "model_name": "m"}],
                    "datasets": [{"path": f"experiments/demo/tasks/{name}"}],
                }
            ),
        )
    dump(experiment / "lists/beta-0.txt", "beta-0\nbeta-2\nbeta-4\n")
    dump(experiment / "lists/beta-1.txt", "beta-1\nbeta-3\nbeta-5\n")
    dump(experiment / "agent/agent-config.yaml", "model: m\n")
    runner = {"hardware": GPU_A, "walltime_seconds": 60, "model_server": SERVER}
    dump(experiment / "runner.yaml", yaml.safe_dump(runner))
    agent = {"import_path": ONE, "model_name": "m", "kwargs": {"depth": 2}}
    job = {"job_name": "base", "agents": [agent]}
    base = {"agent": {"model": "m"}, "job": job, "runner": runner}
    dump(experiment / "variants/base.yaml", yaml.safe_dump(base))
    for gpu in ("a", "b"):
        dump(root / CONNECTIONS / f"gpu-{gpu}.yaml", "max_attempts: 1\n")
    config = {
        "seed": 7,
        "model": "m",
        "benchmarks": {
            "alpha": {
                "job": "job-alpha.yaml",
                "dataset": "experiments/demo/tasks/alpha",
                "chunks": {
                    "random": {
                        "first": 4,
                        "step": 0.25,
                        "stratify": {"file": "tests/expected.json", "keys": ["kind"]},
                    }
                },
                "rubric_per_stratum": 1,
            },
            "beta": {
                "job": "job-beta.yaml",
                "dataset": "experiments/demo/tasks/beta",
                "chunks": {"lists": ["lists/beta-0.txt", "lists/beta-1.txt"]},
            },
        },
        "methods": {"one": ONE, "two-step": TWO},
        "base_variant": "variants/base.yaml",
        "gpus": {
            "a": {"connection": f"{CONNECTIONS}/gpu-a.yaml", "hardware": GPU_A},
            "b": {"connection": f"{CONNECTIONS}/gpu-b.yaml", "hardware": GPU_B},
        },
        "phases": [
            {"name": "fill", "covered_by": ["a", "b"], "run_on": "b"},
            {"name": "only-b", "covered_by": ["b"], "run_on": "b", "after": "fill"},
        ],
        "campaign": {"max_tasks": 3, "prefix": "demo", "walltime_seconds": 120},
    }
    path = experiment / "waves.yaml"
    dump(path, yaml.safe_dump(config, sort_keys=False))
    return path


def edit_config(path: Path, change) -> None:
    data = yaml.safe_load(path.read_text())
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def receipt(job="alpha", variant=None, task_list=None, shard=None, gpu="a", runner=None):
    value = {
        "job": f"experiments/demo/job-{job}.yaml",
        "variant": variant,
        "shard": shard,
        "task_list": task_list,
        "runner_config": f"{CONNECTIONS}/gpu-{gpu}.yaml",
        "walltime_seconds": 60,
    }
    return {**value, "runner": runner} if runner else value


def trial_files(name, bench, number, agent, method, finished, scored) -> dict:
    folder = f"logs/job/{name}"
    files = {
        f"{folder}/result.json": {
            "task_name": name.split("__")[0],
            "trial_name": name,
            "source": "datasets-0",
            "config": {
                "agent": {"import_path": agent, "model_name": "m"},
                "task": {"path": f"/tmp/w/staged/datasets-0/{name.split('__')[0]}"},
            },
            "agent_info": {"name": method},
            "agent_result": {},
            "verifier_result": {"rewards": {"reward": 1}} if scored else None,
            "exception_info": None if scored else {"exception_type": "RuntimeError"},
            "started_at": "2026-01-01T00:00:00Z",
            "finished_at": finished,
        },
        f"{folder}/agent/trajectory.json": {
            "steps": [{"source": "agent", "metrics": {"prompt_tokens": 10, "completion_tokens": 2}}]
        },
        f"{folder}/agent/rag_trace.json": {
            "snapshot_sha256": "snap",
            "final_prompt_sha256": f"prompt-{number}",
            "truncated_passages": 1,
            "docs": [],
        },
    }
    if scored:
        files[f"{folder}/verifier/details.json"] = {"benchmark": bench, "metrics": {"f1": 0.5}}
    return files


def fetch(run: Path, trials, *, gpu="GPU A", state="completed") -> None:
    """Write what a fetch leaves: the archive, a hardware record, and the fetch manifest.

    trials: (task, method, finished_at, scored) tuples.
    """
    if gpu:
        dump(
            run / "evaluation/.controller/hardware-1.json",
            {
                "attempt": 1,
                "gpus": [{"name": gpu, "memory_mb": 1000}],
                "node": "n1",
                "verified": True,
            },
        )
    files = {}
    for number, (name, method, finished, scored) in enumerate(trials):
        agent = ONE if method == "one" else TWO
        bench = name.split("-")[0]
        files |= trial_files(f"{name}__{method}", bench, number, agent, method, finished, scored)
    write_archive(run / "evaluation/harbor-jobs.tar.gz", files)
    if state:
        dump(run / "results/evaluation-manifest.json", {"campaign_state": state})


def add_run(experiment, run_id, trials, *, gpu="GPU A", job="alpha", state="completed") -> Path:
    run = experiment / "output" / run_id
    dump(run / RECEIPT, receipt(job))
    fetch(run, trials, gpu=gpu, state=state)
    return run


def write_archive(path: Path, files: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as bundle:
        for name, value in files.items():
            data = json.dumps(value).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))


def fake_status(states: dict):
    calls = []

    def status(run_id, receipt):
        calls.append(run_id)
        value = states[run_id]
        if isinstance(value, Exception):
            raise value
        return {"id": run_id, "state": value}

    return status, calls


def test_plan_is_deterministic_stratified_and_never_overwritten(config_path, capsys):
    config = load_config(config_path)
    plan = build_plan(config)
    assert build_plan(config) == plan
    alpha, beta = plan["benchmarks"]["alpha"], plan["benchmarks"]["beta"]
    assert [len(chunk) for chunk in alpha["chunks"]] == [4, 3, 3, 2]
    assert beta["chunks"] == [["beta-0", "beta-2", "beta-4"], ["beta-1", "beta-3", "beta-5"]]
    assert [wave["tasks"] for wave in plan["waves"]] == [
        {"alpha": 4, "beta": 3},
        {"alpha": 3, "beta": 3},
        {"alpha": 3},
        {"alpha": 2},
    ]
    # Every prefix holds each stratum within one task of its share.
    order = [name for chunk in alpha["chunks"] for name in chunk]
    stratum = {name: s for s, names in alpha["strata"].items() for name in names}
    sizes = Counter(stratum.values())
    seen = Counter()
    for length, name in enumerate(order, 1):
        seen[stratum[name]] += 1
        for key, size in sizes.items():
            assert abs(seen[key] - length * size / len(order)) <= 1
    assert sorted(sizes.values()) == [2, 4, 6]
    assert [stratum[name] for name in alpha["rubric"]] == list(
        dict.fromkeys(stratum[n] for n in order)
    )
    assert beta["rubric"] == []
    assert stratified_order(7, "alpha", alpha["strata"]) == order
    assert stratified_order(8, "alpha", alpha["strata"]) != order

    path = write_plan(plan, config.plan_path)
    assert load_plan(path, config) == plan
    with pytest.raises(ValueError, match="plan file exists"):
        write_plan(build_plan(config), path)
    assert main(["waves", "plan", "--config", str(config_path)]) == 2
    assert "plan file exists" in capsys.readouterr().err
    other = config_path.parent / "waves/plan-2.json"
    assert main(["waves", "plan", "--config", str(config_path), "--out", str(other)]) == 0
    assert "change this tree's Unity bundle" in capsys.readouterr().out
    assert other.read_bytes() == path.read_bytes()
    path.write_text(path.read_text().replace("alpha-00", "alpha-99"))
    with pytest.raises(ValueError, match="sha256"):
        load_plan(path, config)


@pytest.mark.parametrize(
    ("lists", "message"),
    [
        ({"beta-1.txt": "beta-1\nbeta-3\nbeta-4\nbeta-5\n"}, "repeats 1 tasks of beta-0.txt"),
        ({"beta-1.txt": "beta-1\nbeta-3\n"}, "leave out 1 tasks: beta-5"),
        ({"beta-1.txt": "beta-1\nbeta-3\nbeta-5\nbeta-9\n"}, "outside beta: beta-9"),
    ],
)
def test_list_chunks_must_partition_the_benchmark(config_path, lists, message):
    for name, text in lists.items():
        (config_path.parent / "lists" / name).write_text(text)
    with pytest.raises(ValueError, match=message):
        build_plan(load_config(config_path))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(extra=1), "top level has unknown keys: extra"),
        (lambda d: d["phases"][1].update(run_on="a"), r"phases\[1\].run_on must be one of"),
        (
            lambda d: d["phases"][0].update(after="only-b"),
            r"phases\[0\].after must name an earlier",
        ),
        (lambda d: d["benchmarks"]["beta"]["chunks"].update(all=True), "exactly one of all"),
        (lambda d: d["benchmarks"]["alpha"]["chunks"]["random"].update(step=2), "step must be"),
        (lambda d: d["gpus"]["b"]["hardware"].pop("gpu_name"), "hardware is missing gpu_name"),
        (lambda d: d["methods"].update(three=ONE), "different import path"),
        (
            lambda d: d["benchmarks"]["alpha"].update(job="variants/base.yaml"),
            "alpha.job must sit in the experiment folder",
        ),
        (lambda d: d.update(verified_only="yes"), "verified_only must be true or false"),
        (lambda d: d.update(runs={"include": "*"}), r"runs\.include must be a list"),
        (
            lambda d: d.update(runs={"exclude": [False]}),
            r"runs\.exclude\[0\] must be a nonempty string",
        ),
        (lambda d: d.update(runs={"pattern": "*"}), "runs has unknown keys: pattern"),
    ],
)
def test_config_errors_name_the_field(config_path, change, message):
    edit_config(config_path, change)
    with pytest.raises(ValueError, match=message):
        load_config(config_path)


def test_allocation_reads_the_gpu_name_and_memory(tmp_path):
    dump(
        tmp_path / "evaluation/.controller/hardware-2.json",
        {"attempt": 2, "gpus": [{"name": "GPU A", "memory_mb": 1000}], "node": "n1"},
    )
    data = Collection()
    read_gpu(tmp_path, data)
    [allocation] = data.allocations
    assert (allocation.attempt, allocation.gpu_count, allocation.node) == (2, 1, "n1")
    assert (allocation.gpu_name, allocation.gpu_memory_mb) == ("GPU A", 1000)


def test_the_gpu_tag_comes_from_the_attempt_that_wrote_the_archive(tmp_path):
    def record(run: Path, name: str, **value) -> None:
        dump(run / "evaluation/.controller" / name, value)

    run = tmp_path / "retried"
    record(run, "hardware-1.json", attempt=1, job_id=11, gpus=[{"name": "GPU A"}], verified=True)
    record(run, "hardware-2.json", attempt=2, job_id=12, gpus=[], verified=False)
    chosen = run_allocation(run)
    # The newest attempt names no GPU, so the GPU stays unknown.
    assert (chosen.attempt, chosen.gpu_name, chosen.verified) == (2, None, False)
    dump(run / "results/evaluation-manifest.json", {"slurm_job_ids": ["11"]})
    assert run_allocation(run).gpu_name == "GPU A"
    other = tmp_path / "unnumbered"
    record(other, "hardware-2.json", gpus=[{"name": "OLD"}])
    record(other, "hardware-10.json", gpus=[{"name": "NEW"}])
    assert run_allocation(other).gpu_name == "NEW"


def test_index_tags_each_trial_with_its_gpu_and_rescans_changed_runs(
    config_path, tmp_path, monkeypatch
):
    experiment = config_path.parent
    config = load_config(config_path)
    store = tmp_path / "cache"
    first = add_run(
        experiment,
        "r1",
        [("alpha-00", "one", "2026-01-01T00:02:00Z", True), ("alpha-00", "two-step", None, False)],
    )
    add_run(experiment, "r2", [("alpha-00", "one", "2026-01-01T00:01:00Z", True)], gpu="GPU B")
    dump(experiment / "output/pending" / RECEIPT, receipt())
    report = update_index(experiment, config.root, store)
    assert (report.runs, report.scanned, report.missing) == (2, ["r1", "r2"], [])
    assert sorted(report.keys) == ["r1", "r2"]
    rows = {(row["run_id"], row["method"]): row for row in iter_rows(store)}
    scored = rows["r1", "one"]
    assert scored["gpu_name"] == "GPU A" and scored["gpu_memory_mb"] == 1000
    assert (scored["node"], scored["attempt"], scored["verified"]) == ("n1", 1, True)
    assert scored["backend"] == "unity"
    assert scored["benchmark"] == "experiments/demo/tasks/alpha"
    assert (scored["task"], scored["model"], scored["import_path"]) == ("alpha-00", "m", ONE)
    assert scored["scored"] and scored["metrics"] == {"f1": 0.5}
    assert scored["usage"] == {"prompt_tokens": 10, "completion_tokens": 2}
    assert scored["fingerprints"] == {
        "snapshot_sha256": "snap",
        "final_prompt_sha256": "prompt-0",
        "truncated_passages": 1,
    }
    failed = rows["r1", "two-step"]
    assert not failed["scored"] and failed["metrics"] is None
    assert failed["exception_type"] == "RuntimeError"
    assert rows["r2", "one"]["gpu_name"] == "GPU B"

    def refuse(*args):
        raise AssertionError("an unchanged run was scanned again")

    scan = index.scan_run
    monkeypatch.setattr(index, "scan_run", refuse)
    report = update_index(experiment, config.root, store)
    assert (report.scanned, report.unchanged) == ([], 2)
    monkeypatch.setattr(index, "scan_run", scan)

    # A new archive replaces the old one. Rows it lacks stay, marked superseded.
    write_archive(
        first / "evaluation/harbor-jobs.tar.gz",
        trial_files("alpha-01__one", "alpha", 0, ONE, "one", "2026-01-01T00:03:00Z", True),
    )
    report = update_index(experiment, config.root, store)
    assert (report.scanned, report.unchanged, report.superseded) == (["r1"], 1, {"r1": 2})
    kept = {row["trial"]: row for row in iter_rows(store) if row["run_id"] == "r1"}
    assert sorted(kept) == ["alpha-00__one", "alpha-00__two-step", "alpha-01__one"]
    assert kept["alpha-00__one"]["superseded"] and kept["alpha-00__one"]["archive_key"]
    assert not kept["alpha-01__one"].get("superseded")
    write_archive(
        first / "evaluation/harbor-jobs.tar.gz",
        trial_files("alpha-02__one", "alpha", 0, ONE, "one", "2026-01-01T00:04:00Z", True),
    )
    report = update_index(experiment, config.root, store)
    assert report.superseded == {"r1": 1}
    assert len([row for row in iter_rows(store) if row["run_id"] == "r1"]) == 4


def test_vanished_archives_and_a_lost_manifest_keep_their_rows(config_path, tmp_path, capsys):
    experiment = config_path.parent
    config = load_config(config_path)
    store = config.index_path(tmp_path / "cache")
    run = add_run(experiment, "r1", [("alpha-00", "one", "2026-01-01T00:02:00Z", True)])
    add_run(experiment, "r2", [("alpha-01", "one", "2026-01-01T00:02:00Z", True)])
    update_index(experiment, config.root, store)
    (run / "evaluation/harbor-jobs.tar.gz").unlink()
    report = update_index(experiment, config.root, store)
    assert (report.runs, report.missing) == (1, ["r1"])
    manifest = store / "manifest.json"
    assert json.loads(manifest.read_text())["runs"]["r1"]["missing_since"]
    assert [row["run_id"] for row in iter_rows(store)] == ["r1", "r2"]

    # A manifest that cannot be read stops the update. Without one, the shards rebuild it.
    manifest.write_text('{"version": 2, "runs": {')
    with pytest.raises(ValueError, match="cannot read"):
        update_index(experiment, config.root, store)
    manifest.unlink()
    report = update_index(experiment, config.root, store)
    assert (report.missing, report.scanned, report.superseded) == (["r1"], ["r2"], {})
    assert [row["run_id"] for row in iter_rows(store)] == ["r1", "r2"]

    args = ["waves", "index", "--config", str(config_path), "--cache-root", str(tmp_path / "cache")]
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "archives vanished for 1 runs, rows kept: r1" in output and "GPU A" in output
    (store / "runs/r1.jsonl").unlink()
    assert main(args) == 0
    assert "index shards are gone for 1 runs: r1" in capsys.readouterr().out


def test_views_pick_the_earliest_scored_row_never_the_best():
    pair = {"benchmark": "alpha", "task": "t", "method": "one", "verified": True}
    rows = [
        {**pair, "run_id": "r-b", "gpu_name": "GPU A", "finished_at": "2026-01-01T02:00:00Z"},
        {**pair, "run_id": "r-c", "gpu_name": "GPU B", "finished_at": "2026-01-01T01:00:00+00:00"},
        {**pair, "run_id": "r-a", "gpu_name": "GPU B", "finished_at": "2026-01-01T01:00:00Z"},
        {**pair, "run_id": "r-0", "gpu_name": "GPU B", "finished_at": "2026-01-01T00:00:00Z"},
    ]
    for row, (scored, score) in zip(rows, [(1, 1.0), (1, 0.0), (1, 0.0), (0, None)], strict=True):
        row.update(scored=bool(scored), metrics={"f1": score}, trial=f"t__{row['run_id']}")
    rows[2]["verified"] = False
    # A copied run folder holds the same trial again.
    rows.append({**rows[1], "run_id": "r-copy"})
    assert [row["run_id"] for row in view(rows)] == ["r-a"]
    assert [row["run_id"] for row in view(rows, verified_only=True)] == ["r-c"]
    assert [row["run_id"] for row in view(rows, ["GPU A"])] == ["r-b"]
    assert view(rows, ["GPU C"]) == []
    assert sorted(row["run_id"] for row in view(rows, mode="all")) == ["r-a", "r-b", "r-c"]
    with pytest.raises(ValueError, match="unknown view"):
        view(rows, mode="best")


def variant(experiment: Path, name: str, agents, hardware, model="m") -> str:
    path = experiment / "variants" / f"{name}.yaml"
    body = {
        "job": {"agents": [{"import_path": agent, "model_name": model} for agent in agents]},
        "runner": {"hardware": hardware},
    }
    dump(path, yaml.safe_dump(body))
    return path.relative_to(experiment.parents[1]).as_posix()


def submit(experiment: Path, run_id: str, value) -> None:
    dump(experiment / "output" / run_id / RECEIPT, value)


def test_unfetched_runs_follow_the_task_list_then_the_shard(config_path, tmp_path):
    experiment = config_path.parent
    config = load_config(config_path)
    both_b = variant(experiment, "both-b", [ONE, TWO], GPU_B)
    other = variant(experiment, "other", [ONE], {**GPU_A, "gpu_name": "GPU C"})
    big = variant(experiment, "big", [ONE], GPU_B, model="big")
    dump(experiment / "lists/sel.txt", "alpha-09\nalpha-00\nalpha-05\nalpha-03\nalpha-07\n")
    selection = {"task_list": "experiments/demo/lists/sel.txt", "shard": "1/2"}
    submit(experiment, "running", receipt(variant=both_b, gpu="b", **selection))
    submit(experiment, "cancelled", receipt(variant=both_b, gpu="b"))
    submit(experiment, "fetchable", receipt(job="beta"))
    for run_id in ("gone", "submitting", "lost"):
        submit(experiment, run_id, receipt())
    submit(experiment, "broken", receipt(job="beta"))
    submit(experiment, "odd", receipt(job="beta"))
    submit(experiment, "big", receipt(variant=big, gpu="b"))
    submit(experiment, "elsewhere", receipt(variant=other))
    submit(experiment, "modal", receipt(runner="modal"))
    submit(experiment, "no-job", receipt(job="missing"))
    submit(experiment, "no-job-ended", receipt(job="missing"))
    submit(experiment, "bad-json", "{")
    then = time.time() - 7200
    os.utime(experiment / "output/gone" / RECEIPT, (then, then))
    states = {
        "running": "running",
        "cancelled": "cancelled",
        "fetchable": "completed",
        "gone": ExecutionNotFoundError("gone"),
        "submitting": ExecutionNotFoundError("submitting"),
        "lost": "running",
        "broken": RuntimeError("controller HTTP 503"),
        "odd": KeyError("campaign"),
        "big": "running",
        "no-job": "running",
        "no-job-ended": "cancelled",
    }
    status, calls = fake_status(states)
    cache = tmp_path / "states.json"
    runs = {run.run_id: run for run in submitted_runs(config, status, {}, cache)}
    assert sorted(calls) == sorted(states)
    assert {run_id: run.kind for run_id, run in runs.items()} == {
        "running": "in flight",
        "cancelled": "ended",
        "fetchable": "fetch pending",
        "gone": "not found",
        "submitting": "unknown",
        "lost": "in flight",
        "broken": "unknown",
        "odd": "unknown",
        "big": "in flight",
        "elsewhere": "ignored",
        "modal": "ignored",
        "no-job": "unreadable",
        "no-job-ended": "ended",
        "bad-json": "unreadable",
    }
    # The list selects 00, 03, 05, 07, 09 in sorted order; shard 1/2 keeps 03 and 07.
    assert runs["running"].gpu == "b"
    assert runs["running"].pairs == {
        ("alpha", name, method)
        for name in ("alpha-03", "alpha-07")
        for method in ("one", "two-step")
    }
    assert runs["cancelled"].pairs == frozenset()
    assert runs["fetchable"].pairs == {("beta", f"beta-{n}", "one") for n in range(6)}
    assert len(runs["broken"].pairs) == 6 and "503" in runs["broken"].note
    assert "KeyError" in runs["odd"].note and "may still be running" in runs["submitting"].note
    # Another model's run holds back nothing of this plan.
    assert runs["big"].pairs == frozenset()
    assert "job-missing.yaml" in runs["no-job"].note and not runs["no-job"].pairs
    assert json.loads(cache.read_text()).keys() == {
        "running",
        "cancelled",
        "fetchable",
        "lost",
        "big",
        "no-job",
        "no-job-ended",
    }
    calls.clear()
    states["lost"] = ExecutionNotFoundError("lost")
    runs = {run.run_id: run for run in submitted_runs(config, status, {}, cache)}
    assert "cancelled" not in calls and "fetchable" not in calls and "lost" in calls
    assert runs["lost"].kind == "unknown" and "no longer knows" in runs["lost"].note


def test_fetched_runs_hold_back_tasks_until_their_rows_are_final(config_path, tmp_path):
    experiment = config_path.parent
    config = load_config(config_path)
    trial = [("alpha-00", "one", "2026-01-01T00:00:00Z", True)]
    add_run(experiment, "final", trial)
    add_run(experiment, "retrying", trial, state="running")
    add_run(experiment, "unpacked", trial, state=None)
    add_run(experiment, "no-hardware", trial, gpu=None, state=None)
    report = update_index(experiment, config.root, tmp_path / "cache")
    add_run(experiment, "late", trial)
    status, calls = fake_status({"retrying": "running", "unpacked": "completed"})
    runs = {run.run_id: run for run in submitted_runs(config, status, report.keys)}
    assert sorted(calls) == ["retrying", "unpacked"]
    assert {run_id: run.kind for run_id, run in runs.items()} == {
        "late": "not indexed",
        "no-hardware": "unknown",
        "retrying": "in flight",
    }
    alpha = {("alpha", f"alpha-{n:02}", "one") for n in range(12)}
    assert all(run.pairs == alpha and run.gpu == "a" for run in runs.values())


@pytest.mark.parametrize(
    "state", ["completed", "failed", "cancelled", ExecutionNotFoundError("partial")]
)
def test_partial_fetch_still_holds_tasks_after_campaign_ends(config_path, tmp_path, state):
    experiment = config_path.parent
    config = load_config(config_path)
    add_run(
        experiment, "partial", [("alpha-00", "one", "2026-01-01T00:00:00Z", True)], state="running"
    )
    report = update_index(experiment, config.root, tmp_path / "cache")
    states = tmp_path / "states.json"
    running, _ = fake_status({"partial": "running"})
    submitted_runs(config, running, report.keys, states)
    status, _ = fake_status({"partial": state})
    (run,) = submitted_runs(config, status, report.keys, states)
    assert run.kind == "fetch pending"
    assert run.pairs == {("alpha", f"alpha-{n:02}", "one") for n in range(12)}


def test_read_time_filters_do_not_change_the_plan_hash(config_path):
    before = build_plan(load_config(config_path))
    raw = yaml.safe_load(config_path.read_text())
    raw.update(verified_only=True, runs={"exclude": ["test-*"]})
    config_path.write_text(yaml.safe_dump(raw))
    assert build_plan(load_config(config_path)) == before
    raw["seed"] += 1
    config_path.write_text(yaml.safe_dump(raw))
    assert load_config(config_path).sha256 != before["config_sha256"]


def test_pending_benchmark_is_visible_without_changing_the_frozen_plan(config_path):
    original = build_plan(load_config(config_path))
    raw = yaml.safe_load(config_path.read_text())
    raw["pending_benchmarks"] = {"gamma": "Corpus build pending"}
    config_path.write_text(yaml.safe_dump(raw))
    config = load_config(config_path)
    assert config.pending_benchmarks == {"gamma": "Corpus build pending"}
    assert build_plan(config) == original
    raw["pending_benchmarks"]["alpha"] = "Corpus build pending"
    config_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="also names a scheduled benchmark"):
        load_config(config_path)


@pytest.mark.parametrize("line", ["{", "[]"])
def test_invalid_shard_error_names_the_file_and_line(config_path, tmp_path, capsys, line):
    config = load_config(config_path)
    cache = tmp_path / "cache"
    shard = config.index_path(cache) / "runs" / "broken.jsonl"
    dump(shard, "{}\n" + line + "\n")
    assert main(["waves", "index", "--config", str(config_path), "--cache-root", str(cache)]) == 2
    error = capsys.readouterr().err
    assert f"{shard}:2:" in error and "run waves index again" in error


def test_non_object_plan_error_names_the_file(config_path, tmp_path, capsys):
    plan = tmp_path / "plan.json"
    dump(plan, [])
    assert main(["waves", "status", "--config", str(config_path), "--plan", str(plan)]) == 2
    assert f"cannot read plan {plan}: expected a JSON object" in capsys.readouterr().err


@pytest.fixture
def scenario(config_path):
    """Wave 1 of beta has one method done on GPU A, two-step done once on GPU B, one two-step
    result failed, and one in flight on GPU B. Alpha has no results."""
    experiment = config_path.parent
    add_run(
        experiment,
        "r-a",
        [(f"beta-{n}", "one", f"2026-01-01T00:0{n}:00Z", True) for n in (0, 2, 4)],
        job="beta",
    )
    add_run(
        experiment,
        "r-b",
        [("beta-0", "two-step", "2026-01-01T01:00:00Z", True), ("beta-2", "two-step", None, False)],
        gpu="GPU B",
        job="beta",
    )
    dump(experiment / "lists/beta-4.txt", "beta-4\n")
    two_b = variant(experiment, "two-b", [TWO], GPU_B)
    submit(
        experiment,
        "flying",
        receipt(job="beta", variant=two_b, gpu="b", task_list="experiments/demo/lists/beta-4.txt"),
    )
    config = load_config(config_path)
    write_plan(build_plan(config), config.plan_path)
    return config_path


def run_json(args: list[str], capsys) -> dict:
    assert main(args) == 0
    return json.loads(capsys.readouterr().out)


def use_status(monkeypatch, states: dict) -> list:
    status, calls = fake_status(states)
    monkeypatch.setattr(commands, "runner_status", lambda root: status)
    return calls


def test_status_counts_done_in_flight_and_missing_per_phase(
    scenario, tmp_path, monkeypatch, capsys
):
    calls = use_status(monkeypatch, {"flying": "running", "old": ExecutionNotFoundError("old")})
    submit(scenario.parent, "old", receipt(job="beta"))
    then = time.time() - 7200
    os.utime(scenario.parent / "output/old" / RECEIPT, (then, then))
    base = ["waves", "status", "--config", str(scenario), "--cache-root", str(tmp_path / "c")]
    report = run_json([*base, "--json"], capsys)
    assert sorted(calls) == ["flying", "old"]
    assert report["submitted_runs"]["in flight"] == ["flying"]
    fill, only_b = report["phases"]
    assert (fill["state"], only_b["state"]) == ("active", "waiting for fill")
    assert fill["incomplete_waves"] == [1, 2, 3, 4] and fill["open_waves"] == 1
    table = {(r["benchmark"], r["method"]): r for r in fill["benchmarks"]}
    numbers = ("planned", "done", "in_flight", "unknown", "missing")
    assert [table["beta", "one"][k] for k in numbers] == [3, 3, 0, 0, 0]
    assert [table["beta", "two-step"][k] for k in numbers] == [3, 1, 1, 0, 1]
    assert [table["alpha", "one"][k] for k in numbers] == [4, 0, 0, 0, 4]
    chunks = {(c["wave"], c["benchmark"]): c for c in fill["chunks"]}
    assert chunks[1, "beta"]["complete_tasks"] == 1
    assert (chunks[1, "beta"]["missing_pairs"], chunks[1, "beta"]["in_flight_pairs"]) == (1, 1)
    assert chunks[1, "alpha"]["missing_pairs"] == 8
    only = {(r["benchmark"], r["method"]): r for r in only_b["benchmarks"]}
    assert only["beta", "one"]["done"] == 0 and only["beta", "two-step"]["done"] == 1
    gpus = {row["gpu"]: row for row in report["gpus"]}
    assert (gpus["a"]["rows"], gpus["a"]["scored"], gpus["a"]["unverified"]) == (3, 3, 0)
    assert (gpus["b"]["rows"], gpus["b"]["scored"], gpus["b"]["runs"]) == (2, 1, 1)
    # An old receipt the controller does not know holds nothing back, but it is named.
    assert report["warnings"] == ["note: the controller has no campaign for 1 old receipts: old"]
    assert main([*base, "--phase", "only-b"]) == 0
    text = capsys.readouterr().out
    assert "phase only-b: waves 1-1 of 4 open" in text
    assert "submitted runs: 1 in flight, 0 fetch pending" in text
    assert re.search(r"beta\s+one\s+3\s+0\s+0\s+0\s+3", text)


def test_run_filters_apply_to_views_and_status(scenario, tmp_path, monkeypatch, capsys):
    experiment = scenario.parent
    add_run(
        experiment,
        "r-smoke",
        [
            ("beta-0", "two-step", "2026-01-01T00:00:00Z", True),
            ("beta-2", "two-step", "2026-01-01T00:00:00Z", True),
        ],
        gpu="GPU B",
        job="beta",
    )
    add_run(experiment, "other", [("alpha-00", "one", "2026-01-01T00:00:00Z", True)])
    submit(
        experiment, "flying-smoke", json.loads((experiment / "output/flying" / RECEIPT).read_text())
    )
    calls = use_status(monkeypatch, {"flying": "running"})
    edit_config(
        scenario,
        lambda d: d.update(runs={"include": ["r-*", "flying*"], "exclude": ["*smoke*"]}),
    )
    cache = tmp_path / "c"
    options = ["--config", str(scenario), "--cache-root", str(cache), "--json"]
    report = run_json(["waves", "status", *options], capsys)
    table = {(r["benchmark"], r["method"]): r for r in report["phases"][0]["benchmarks"]}
    assert table["beta", "two-step"]["done"] == 1
    assert table["alpha", "one"]["done"] == 0
    assert table["beta", "two-step"]["in_flight"] == 1
    assert report["submitted_runs"]["in flight"] == ["flying"]
    assert calls == ["flying"]

    config = load_config(scenario)
    store = config.index_path(cache)
    raw = list(iter_rows(store))
    assert Counter(row["run_id"] for row in raw) == {"r-a": 3, "r-b": 2, "r-smoke": 2, "other": 1}
    selected = view(iter_rows(store, runs=config.runs))
    assert [row["run_id"] for row in selected if row["method"] == "two-step"] == ["r-b"]
    assert [row["run_id"] for row in view(raw) if row["method"] == "two-step"] == [
        "r-smoke",
        "r-smoke",
    ]
    index = run_json(["waves", "index", *options], capsys)
    for summary in (report["index"], index):
        assert (summary["excluded_runs"], summary["excluded_rows"]) == (2, 3)


def test_unverified_rows_are_shown_and_can_be_left_out(scenario, tmp_path, monkeypatch, capsys):
    use_status(monkeypatch, {"flying": "running"})
    trial = ("alpha-00", "one", "2026-01-01T00:00:00Z", True)
    run = add_run(scenario.parent, "unverified", [trial])
    record = run / "evaluation/.controller/hardware-1.json"
    record.write_text(json.dumps({**json.loads(record.read_text()), "verified": False}))
    base = ["waves", "status", "--config", str(scenario), "--cache-root", str(tmp_path / "c")]

    def alpha_one(report: dict) -> int:
        rows = report["phases"][0]["benchmarks"]
        return next(r["done"] for r in rows if (r["benchmark"], r["method"]) == ("alpha", "one"))

    report = run_json([*base, "--json"], capsys)
    assert {row["gpu"]: row["unverified"] for row in report["gpus"]} == {"a": 1, "b": 0}
    assert report["index"]["unverified_runs"] == ["unverified"]
    assert alpha_one(report) == 1
    edit_config(scenario, lambda d: d.update(verified_only=True))
    assert alpha_one(run_json([*base, "--json"], capsys)) == 0
    index_args = ["waves", "index", "--config", str(scenario), "--cache-root", str(tmp_path / "c")]
    assert main(index_args) == 0
    assert "1 runs have rows without a verified hardware record: unverified" in (
        capsys.readouterr().out
    )


def test_reconcile_groups_missing_methods_and_never_replaces_folders(
    scenario, tmp_path, monkeypatch, capsys
):
    states = {"flying": "running"}
    use_status(monkeypatch, states)
    experiment = scenario.parent
    base = ["waves", "reconcile", "--config", str(scenario), "--cache-root", str(tmp_path / "c")]
    result = run_json([*base, "--json"], capsys)
    assert (result["phase"], result["waves"]) == ("fill", [1])
    campaigns = result["campaigns"]
    # Alpha lacks both methods on four tasks: two parts of two. Beta lacks two-step on beta-2.
    assert [(c["benchmark"], c["methods"], c["tasks"]) for c in campaigns] == [
        ("beta", ["two-step"], 1),
        ("alpha", ["one", "two-step"], 2),
        ("alpha", ["one", "two-step"], 2),
    ]
    assert re.fullmatch(r"demo-b-w1-beta-c1-ts-[0-9a-f]{8}", campaigns[0]["run_id"])
    assert all(
        re.fullmatch(r"demo-b-w1-alpha-c1-all-[0-9a-f]{8}", c["run_id"]) for c in campaigns[1:]
    )
    assert any("change this tree's Unity bundle" in line for line in result["warnings"])
    plan = load_plan(experiment / "waves/plan.json")
    first = plan["benchmarks"]["alpha"]["chunks"][0]
    folder = experiment / "waves/campaigns" / campaigns[-1]["run_id"]
    assert (folder / "tasks.txt").read_text().split() == sorted(first[:2])
    composed = yaml.safe_load((folder / "variant.yaml").read_text())
    # Agent settings of the base variant carry over.
    assert composed["job"]["agents"] == [
        {"import_path": ONE, "model_name": "m", "kwargs": {"depth": 2}},
        {"import_path": TWO, "model_name": "m"},
    ]
    assert composed["job"]["job_name"] == campaigns[-1]["run_id"]
    assert composed["runner"]["hardware"] == GPU_B
    assert composed["runner"]["model_server"] == SERVER
    assert composed["connection"] == f"{CONNECTIONS}/gpu-b.yaml"
    assert composed["agent"] == {"model": "m"}
    command = campaigns[-1]["command"]
    assert command.startswith("python -m agentic_eval.cli submit --runner unityhpc")
    assert (
        f"--task-list experiments/demo/waves/campaigns/{campaigns[-1]['run_id']}/tasks.txt"
        in command
    )
    assert command.endswith(f"--run-id {campaigns[-1]['run_id']} experiments/demo/job-alpha.yaml")

    variant_path = folder / "variant.yaml"
    preserved = "# Identical settings, different formatting\n" + variant_path.read_text()
    variant_path.write_text(preserved)
    again = run_json([*base, "--json"], capsys)
    assert [c["run_id"] for c in again["campaigns"]] == [c["run_id"] for c in campaigns]
    assert not any(c["new"] for c in again["campaigns"]) and again["warnings"] == []
    assert variant_path.read_text() == preserved
    assert main(base) == 0
    assert all(line.startswith(("# ", "python ")) for line in capsys.readouterr().out.splitlines())

    # The beta campaign ran and failed: its tasks are missing again, under a new id.
    beta = campaigns[0]
    submit(
        experiment,
        beta["run_id"],
        receipt(
            job="beta",
            variant=f"experiments/demo/waves/campaigns/{beta['run_id']}/variant.yaml",
            gpu="b",
            task_list=f"experiments/demo/waves/campaigns/{beta['run_id']}/tasks.txt",
        ),
    )
    states[beta["run_id"]] = "failed"
    retry = run_json([*base, "--json"], capsys)["campaigns"]
    assert retry[0]["run_id"] == f"{beta['run_id']}-r2"

    (folder / "tasks.txt").write_text("alpha-99\n")
    assert main(base) == 2
    assert "never replaced" in capsys.readouterr().err


def test_a_run_fetched_during_the_command_still_holds_its_tasks(
    scenario, tmp_path, monkeypatch, capsys
):
    experiment = scenario.parent
    calls = use_status(monkeypatch, {"flying": "running"})
    scan = commands.submitted_runs

    def fetch_first(*args):
        # Another session fetches "flying" after the index pass of this command.
        fetch(experiment / "output/flying", [("beta-4", "two-step", None, True)], gpu="GPU B")
        return scan(*args)

    monkeypatch.setattr(commands, "submitted_runs", fetch_first)
    base = ["waves", "reconcile", "--config", str(scenario), "--cache-root", str(tmp_path / "c")]
    result = run_json([*base, "--json"], capsys)
    [beta] = [c for c in result["campaigns"] if c["benchmark"] == "beta"]
    tasks = (experiment / "waves/campaigns" / beta["run_id"] / "tasks.txt").read_text()
    assert tasks.split() == ["beta-2"] and calls == []
    assert any(line.startswith("warning: not indexed run flying") for line in result["warnings"])


def test_reconcile_stops_while_a_submitted_run_cannot_be_read(
    scenario, tmp_path, monkeypatch, capsys
):
    experiment = scenario.parent
    calls = use_status(monkeypatch, {"flying": "running", "maybe": "running"})
    both = variant(experiment, "both-b", [ONE, TWO], GPU_B)
    dump(experiment / "lists/some.txt", "alpha-00\n")
    some = "experiments/demo/lists/some.txt"
    submit(experiment, "maybe", receipt(variant=both, gpu="b", task_list=some))
    (experiment / "lists/some.txt").unlink()
    base = ["--config", str(scenario), "--cache-root", str(tmp_path / "c")]
    assert main(["waves", "reconcile", *base]) == 2
    assert "cannot tell which tasks 1 submitted runs hold: maybe" in capsys.readouterr().err
    assert "maybe" in calls
    assert main(["waves", "status", *base]) == 0
    assert "warning: unreadable run maybe: in flight; FileNotFoundError" in (
        capsys.readouterr().out
    )
    result = run_json(["waves", "reconcile", *base, "--ignore-unreadable", "--json"], capsys)
    assert result["campaigns"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to read-only folders")
def test_waves_errors_are_one_line(scenario, tmp_path, monkeypatch, capsys):
    use_status(monkeypatch, {"flying": "running"})
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    args = ["waves", "reconcile", "--config", str(scenario), "--cache-root", str(tmp_path / "c")]
    try:
        assert main([*args, "--out", str(locked / "campaigns")]) == 2
    finally:
        locked.chmod(0o755)
    assert "Permission denied" in capsys.readouterr().err
    # A task selection in the environment would change the plan and the tasks of runs.
    monkeypatch.setenv("EVAL_SHARD", "0/2")
    assert main(["waves", "plan", "--config", str(scenario), "--out", str(tmp_path / "p")]) == 2
    assert "unset EVAL_SHARD first" in capsys.readouterr().err


def test_the_next_phase_starts_when_its_after_phase_is_complete(config_path):
    config = load_config(config_path)
    plan = build_plan(config)
    rows = [
        {
            "benchmark": name,
            "task": member,
            "method": method,
            "run_id": "r",
            "gpu_name": "GPU A",
            "scored": True,
            "finished_at": "2026-01-01T00:00:00Z",
        }
        for name, entry in plan["benchmarks"].items()
        for chunk in entry["chunks"]
        for member in chunk
        for method in config.methods
    ]
    coverages = [phase_coverage(config, plan, rows, [], phase) for phase in config.phases]
    assert [c.complete for c in coverages] == [True, False]
    assert active_phase(coverages).phase.name == "only-b"
    out = config.campaigns_path
    result = reconcile(config, plan, coverages, out, waves=2)
    assert (result.phase, result.waves) == ("only-b", [1, 2])
    assert {c.wave for c in result.campaigns} == {1, 2}
    assert result.campaigns[-1].wave == 1 and result.campaigns[-1].benchmark == "alpha"
    assert all(c.gpu == "b" and c.methods == ("one", "two-step") for c in result.campaigns)
    kept, skipped = attribute(config, plan, [{**rows[0], "model": "other"}])
    assert (kept, skipped) == ([], Counter({"other model": 1}))


def test_timed_campaigns_pack_open_waves_without_repeating_pairs(config_path, tmp_path):
    config = load_config(config_path)
    config = replace(config, campaign=replace(config.campaign, max_tasks=4, target_minutes=90))
    plan = build_plan(config)
    methods = tuple(config.methods)
    first = Chunk(1, "alpha", ["done", "a", "b"], missing={"a": methods, "b": methods})
    second = Chunk(
        2,
        "alpha",
        ["in-flight", "c", "d", "e"],
        missing={
            "c": methods,
            "d": methods,
            "e": methods[1:],
        },
        in_flight=Counter({"one": 1}),
    )
    third = Chunk(3, "alpha", ["later"], missing={"later": methods})
    coverage = [Coverage(config.phases[0], [first, second, third])]
    result = reconcile(config, plan, coverage, tmp_path / "campaigns", waves=2)
    [campaign] = result.campaigns
    assert campaign.tasks == ("a", "b", "c", "d")
    assert campaign.methods == methods and campaign.wave == 1
    assert "-pack-" in campaign.run_id
    assert campaign.estimated_minutes == 2.4
    aged = {group: stamp - 3601 for group, stamp in result.deferred_since.items()}
    result = reconcile(config, plan, coverage, tmp_path / "campaigns", waves=2, deferred_since=aged)
    assert {(c.tasks, c.methods) for c in result.campaigns} == {
        (("a", "b", "c", "d"), methods),
        (("e",), methods[1:]),
    }
    assert [c.wave for c in result.campaigns] == [2, 1]


def test_timed_campaign_flushes_only_remaining_group(config_path, tmp_path):
    config = load_config(config_path)
    config = replace(config, campaign=replace(config.campaign, target_minutes=90))
    plan = build_plan(config)
    chunk = Chunk(1, "alpha", ["left"], missing={"left": ("one",)})
    result = reconcile(config, plan, [Coverage(config.phases[0], [chunk])], tmp_path / "campaigns")
    assert [c.tasks for c in result.campaigns] == [("left",)]


def test_timed_campaign_uses_gpu_method_throughput_and_caps_tasks(config_path, tmp_path):
    config = load_config(config_path)
    config = replace(config, campaign=replace(config.campaign, max_tasks=5, target_minutes=90))
    plan = build_plan(config)
    methods = tuple(config.methods)
    tasks = [f"task-{i}" for i in range(35)]
    chunk = Chunk(1, "alpha", tasks, missing=dict.fromkeys(tasks, methods))
    # Twenty pairs share 4000 wall seconds. The second method accounts for 75%.
    rows = [
        {
            "run_id": "sample",
            "benchmark": "alpha",
            "gpu_name": "GPU B",
            "method": method,
            "scored": True,
            "started_at": start,
            "finished_at": "2026-01-01T01:06:40Z",
        }
        for method, start in zip(
            methods, ("2026-01-01T00:44:26.666667Z", "2026-01-01T00:00:00Z"), strict=True
        )
        for _ in range(10)
    ]
    assert measured_rates(rows) == pytest.approx(
        {
            ("alpha", methods[0], "GPU B"): 100,
            ("alpha", methods[1], "GPU B"): 300,
        }
    )
    # The two benchmarks share the same pilot allocation and the same elapsed time.
    split_benchmarks = [
        {**row, "benchmark": "beta" if i % 2 else "alpha"} for i, row in enumerate(rows)
    ]
    assert measured_rates(split_benchmarks) == pytest.approx(
        {
            (bench, method, "GPU B"): seconds
            for bench in ("alpha", "beta")
            for method, seconds in zip(methods, (100, 300), strict=True)
        }
    )
    coverage = [Coverage(config.phases[0], [chunk])]
    result = reconcile(config, plan, coverage, tmp_path / "capped", rows=rows)
    assert [len(c.tasks) for c in result.campaigns] == [5] * 7
    # Raising the task cap leaves the runtime cap in effect.
    config = replace(config, campaign=replace(config.campaign, max_tasks=100))
    result = reconcile(config, plan, coverage, tmp_path / "timed", rows=rows)
    assert [len(c.tasks) for c in result.campaigns] == [11, 12, 12]
    assert all(60 <= c.estimated_minutes <= 90 for c in result.campaigns)


@pytest.mark.parametrize("target", [True, 2, 31])
def test_target_minutes_reserves_walltime_headroom(config_path, target):
    edit_config(
        config_path,
        lambda data: data["campaign"].update(walltime_seconds=2400, target_minutes=target),
    )
    with pytest.raises(ValueError, match=r"campaign.target_minutes"):
        load_config(config_path)
