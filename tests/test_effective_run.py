import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from agentic_eval.cli import main
from agentic_eval.jobs import EffectiveRun, validate_job
from agentic_eval.launch import main as launch
from agentic_eval.launch import run_job, stage_job, unpack_run
from agentic_eval.unity import request_for

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").touch()
    experiment = tmp_path / "experiments/sample"
    for dataset, names in {"a": ["z", "b", "a", "f", "c"], "b": ["a"]}.items():
        for name in names:
            task = experiment / dataset / name
            (task / "environment").mkdir(parents=True)
            (task / "tests").mkdir()
            (task / "instruction.md").touch()
            (task / "task.toml").touch()
    job = experiment / "job.yaml"
    job.write_text(
        "job_name: sample\nagents: [{name: oracle}]\n"
        "datasets: [{path: experiments/sample/a}, {path: experiments/sample/b}]\n"
    )
    (experiment / "agent").mkdir()
    (experiment / "agent/agent-config.yaml").write_text(
        "model: base\nsampling: {temperature: 0.7, top_p: 0.8}\n"
    )
    (experiment / "runner.yaml").write_text(
        "walltime_seconds: 90\nmodel_server: {mode: none}\n"
        "hardware: {id: sample, gpu_count: 0, allocated_cpus: 2, allocated_memory_mb: 1024}\n"
    )
    return job


def _selected(staged):
    data = yaml.safe_load(staged.read_text())
    assert all("task_names" not in dataset for dataset in data["datasets"])
    return {
        Path(dataset["path"]).name: {task.name for task in Path(dataset["path"]).iterdir()}
        for dataset in data["datasets"]
    }


def test_shards_partition_sorted_names_and_drop_empty_datasets(job, tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_SHARD", "0/2")
    first = _selected(stage_job(job, tmp_path / "first"))
    monkeypatch.setenv("EVAL_SHARD", "1/2")
    second = _selected(stage_job(job, tmp_path / "second"))
    assert first == {"datasets-0": {"a", "c", "z"}, "datasets-1": {"a"}}
    assert second == {"datasets-0": {"b", "f"}}
    assert first["datasets-0"].isdisjoint(second["datasets-0"])
    assert first["datasets-0"] | second["datasets-0"] == {"a", "b", "c", "f", "z"}

    (tmp_path / "names.txt").write_text("z\na\nb\n")
    monkeypatch.setenv("EVAL_TASK_LIST", "names.txt")
    assert _selected(stage_job(job, tmp_path / "filtered")) == {"datasets-0": {"b"}}
    monkeypatch.setenv("EVAL_SHARD", "4/5")
    with pytest.raises(ValueError, match="empty across all datasets"):
        stage_job(job, tmp_path / "empty")
    monkeypatch.setenv("EVAL_SHARD", "5/5")
    with pytest.raises(ValueError, match="shard must be"):
        validate_job(job)


def test_variant_hardware_merges_and_selection_payload_stays_small(job, tmp_path):
    variant = tmp_path / "variant.yaml"
    variant.write_text(
        "connection: connection.yaml\n"
        "job: {agents: [{import_path: sample:Agent}]}\n"
        "agent: {model: other, sampling: {temperature: 0.4}}\n"
        "runner: {walltime_seconds: 120, hardware: {allocated_cpus: 8}}\n"
    )
    (tmp_path / "connection.yaml").write_text("max_attempts: 2\n")
    names = tmp_path / "names.txt"
    names.write_text("a\n" + "".join(f"task-long-name-{i:05}\n" for i in range(10_000)))
    assert names.stat().st_size > 128 * 1024
    run = EffectiveRun.load(job, variant=variant, shard="0/2", task_list=names)
    request = request_for(tmp_path, job, "probe", run=run)
    env = request.environment
    assert request.hardware["allocated_memory_mb"] == 1024
    assert request.hardware["allocated_cpus"] == 8
    assert request.walltime_seconds == 120
    assert request.max_attempts == 2
    assert env["EVAL_SHARD"] == "0/2"
    assert env["EVAL_TASK_LIST"] == "names.txt"
    assert max(len(value) for value in env.values()) < 1024
    assert json.loads(env["EVAL_AGENT_CONFIG"]) == {
        "model": "other",
        "sampling": {"temperature": 0.4, "top_p": 0.8},
    }
    assert json.loads(env["EVAL_JOB_CONFIG"])["agents"] == [{"import_path": "sample:Agent"}]

    (tmp_path / "explicit.yaml").write_text("max_attempts: 1\n")
    explicit = EffectiveRun.load(job, variant=variant, runner_config=Path("explicit.yaml"))
    assert request_for(tmp_path, job, "probe", run=explicit).max_attempts == 1
    with pytest.raises(ValueError, match="inside the repository"):
        EffectiveRun.load(job, task_list=tmp_path.parent / "outside.txt")


def test_unity_bundle_holds_the_selected_tasks_the_remote_run_selects(job, tmp_path, monkeypatch):
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    (tmp_path / "names.txt").write_text("b\nc\nf\na\n")
    run = EffectiveRun.load(
        job, runner_config=Path("connection.yaml"), shard="1/2", task_list=Path("names.txt")
    )
    request = request_for(tmp_path, job, "probe", run=run)
    tasks = request.bundle / "experiments/sample"
    assert {p.parent.relative_to(tasks).as_posix() for p in tasks.rglob("task.toml")} == {
        "a/a",
        "a/b",
        "a/c",
        "a/f",
        "b/a",
    }
    for name, value in request.environment.items():
        monkeypatch.setenv(name, value)
    remote = EffectiveRun.load(request.bundle / request.argv[2])
    for dataset in run.validated_job().datasets:
        assert [t.name for t in remote.dataset_tasks(dataset)] == [
            t.name for t in run.dataset_tasks(dataset)
        ]

    monkeypatch.delenv("EVAL_SHARD")
    (tmp_path / "names.txt").write_text("z\n")
    run = EffectiveRun.load(job, runner_config=Path("connection.yaml"), task_list=Path("names.txt"))
    with pytest.raises(ValueError, match="experiments/sample/b is selected; drop it"):
        request_for(tmp_path, job, "probe", run=run)


def test_variant_job_keeps_bundled_task_filters_without_transporting_names(
    job, tmp_path, monkeypatch
):
    base = yaml.safe_load(job.read_text())
    base["datasets"][0]["task_names"] = ["z"]
    job.write_text(yaml.safe_dump(base))
    variant = tmp_path / "variant.yaml"
    variant.write_text("job: {job_name: renamed}\n")
    run = EffectiveRun.load(job, variant=variant)
    monkeypatch.setenv("EVAL_JOB_CONFIG", run.environment["EVAL_JOB_CONFIG"])
    assert "task_names" not in run.environment["EVAL_JOB_CONFIG"]
    assert _selected(stage_job(job, tmp_path / "staged")) == {
        "datasets-0": {"z"},
        "datasets-1": {"a"},
    }


@pytest.mark.parametrize("custom_staging", [False, True])
def test_local_harbor_receives_effective_job_and_imports_experiment_tools(
    job, tmp_path, monkeypatch, custom_staging
):
    experiment = job.parent
    (experiment / "agent/prompts").mkdir()
    (experiment / "agent/prompts/system.md").touch()
    (experiment / "tools").mkdir()
    (experiment / "tools/custom_agent.py").write_text("LABEL = 'experiment agent'\n")
    config = yaml.safe_load(job.read_text())
    config["job_name"] = "overlaid"
    config["agents"] = [{"import_path": "custom_agent:Agent"}]
    monkeypatch.setenv("EVAL_JOB_CONFIG", json.dumps(config))
    assert validate_job(job).job_name == "overlaid"

    harbor = tmp_path / "harbor"
    harbor.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, yaml\n"
        "from pathlib import Path\n"
        "from custom_agent import LABEL\n"
        "config = Path(sys.argv[sys.argv.index('--config') + 1])\n"
        "Path('harbor-output.json').write_text(json.dumps([LABEL, os.environ['OPENAI_BASE_URL'],"
        "yaml.safe_load(config.read_text())['job_name'], 'base_url=' in ' '.join(sys.argv)]))\n"
    )
    harbor.chmod(0o755)
    monkeypatch.setattr("agentic_eval.launch.shutil.which", lambda _: str(harbor))
    monkeypatch.setattr("agentic_eval.launch.post_run", lambda *_: None)
    jobs_dir = tmp_path / "output/logs"
    if custom_staging:
        staging_dir = tmp_path / "scratch/staged"
        assert (
            launch(
                [
                    str(job),
                    "--jobs-dir",
                    str(jobs_dir),
                    "--staging-dir",
                    str(staging_dir),
                    "--base-url",
                    "http://localhost:8000/v1",
                ]
            )
            == 0
        )
        assert not (jobs_dir.parent / "staged").exists()
    else:
        staging_dir = jobs_dir.parent / "staged"
        assert run_job(job, jobs_dir, "http://localhost:8000/v1") == 0
    assert _selected(staging_dir / "job.yaml") == {
        "datasets-0": {"a", "b", "c", "f", "z"},
        "datasets-1": {"a"},
    }
    assert json.loads((tmp_path / "harbor-output.json").read_text()) == [
        "experiment agent",
        "http://localhost:8000/v1",
        "overlaid",
        False,
    ]

    config["datasets"] = [{"path": "missing"}]
    monkeypatch.setenv("EVAL_JOB_CONFIG", json.dumps(config))
    with pytest.raises(ValueError, match="dataset path does not exist"):
        validate_job(job)


def test_submit_and_fetch_reuse_receipt_and_reject_changed_flags(job, tmp_path, monkeypatch):
    variant = tmp_path / "variant.yaml"
    variant.write_text(
        "connection: connection.yaml\nrunner: {walltime_seconds: 120, prepare_command: 'true'}\n"
    )
    (tmp_path / "connection.yaml").write_text("max_attempts: 2\n")
    (tmp_path / "names.txt").write_text("a\n")
    output = job.parent / "output/probe"

    class Runner:
        def submit(self, request):
            self.submitted = request
            assert (output / "results/submit-args.json").is_file()
            return {}

        def status(self, identity):
            return {"id": identity}

        def attest(self, request, campaign):
            assert request == self.submitted
            assert campaign["id"] == request.id
            return {"matched": True}

        def fetch(self, identity, destination):
            assert destination == output
            return []

    runner = Runner()

    def load(root, name, configuration):
        assert configuration == tmp_path / "connection.yaml"
        return runner

    monkeypatch.setattr("agentic_eval.cli.load_runner", load)
    assert (
        main(
            [
                "submit",
                str(job),
                "--run-id",
                "probe",
                "--variant",
                str(variant),
                "--shard",
                "0/2",
                "--task-list",
                "names.txt",
                "--walltime-seconds",
                "100",
            ]
        )
        == 0
    )
    receipt = json.loads((output / "results/submit-args.json").read_text())
    assert receipt == {
        "job": "experiments/sample/job.yaml",
        "variant": "variant.yaml",
        "shard": "0/2",
        "task_list": "names.txt",
        "runner_config": "connection.yaml",
        "walltime_seconds": 100,
    }
    fetch = ["fetch", "--run-id", "probe", "--output", str(output)]
    assert main(fetch) == 0
    for flag, mismatch in (
        ("--shard", "1/2"),
        ("--variant", "other.yaml"),
        ("--task-list", "other.txt"),
        ("--runner-config", "other.yaml"),
        ("--walltime-seconds", "120"),
    ):
        assert main([*fetch, flag, mismatch]) == 2


def test_plan_rejects_non_string_prepare_command(job, tmp_path, capsys):
    variant = tmp_path / "variant.yaml"
    variant.write_text("runner: {prepare_command: [python, prepare.py]}\n")
    assert main(["plan", str(job), "--run-id", "probe", "--variant", str(variant)]) == 2
    assert "prepare_command must be a string" in capsys.readouterr().err


@pytest.mark.parametrize("terminate", [False, True], ids=["normal-exit", "sigterm"])
def test_unity_archive_layout_with_and_without_scratch(job, tmp_path, monkeypatch, terminate):
    experiment = job.parent
    prompt = experiment / "agent/prompts/system.md"
    prompt.parent.mkdir()
    prompt.touch()
    sandbox = experiment / "sandbox/sandbox.def"
    sandbox.parent.mkdir()
    sandbox.touch()
    for task in experiment.rglob("task.toml"):
        task.write_text('[environment]\ndocker_image = "sandbox.sif"\n')
    with (experiment / "runner.yaml").open("a") as runner:
        runner.write("prepare_command: 'echo prepared'\n")
    for script_path, artifact in [
        ("trajectory/export.py", "trajectory.jsonl"),
        ("eval/summarize.py", "results/summary.json"),
    ]:
        script = experiment / "tools" / script_path
        script.parent.mkdir(parents=True)
        script.write_text(
            "import sys\nfrom pathlib import Path\n"
            f"(Path(sys.argv[1]) / {artifact!r}).write_text('ok')\n"
        )
    script = tmp_path / "task.sh"
    shutil.copyfile(ROOT / "src/runners/unityhpc/jobs/task.sh", script)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python3"
    python.write_text(f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o755)
    harbor = bin_dir / "harbor"
    harbor.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\nfrom pathlib import Path\n"
        "logs = Path(sys.argv[sys.argv.index('--jobs-dir') + 1])\n"
        "config = Path(sys.argv[sys.argv.index('--config') + 1])\n"
        "assert config == logs.parent / 'staged/job.yaml'\n"
        "trial = logs / 'sample/trial'\n"
        "trial.mkdir(parents=True)\n"
        "(trial / 'result.json').write_text('{}')\n"
        "marker = Path(os.environ['RUN_MARKER'])\n"
        "pending = marker.with_suffix('.pending')\n"
        "pending.write_text(str(logs.parent))\n"
        "pending.rename(marker)\n"
        f"if {terminate!r}:\n    os.execlp('sleep', 'sleep', '60')\n"
    )
    harbor.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.delenv("EVAL_RUNTIME_ROOT", raising=False)
    monkeypatch.delenv("EVAL_MODEL_SERVER_MODE", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    invalid_scratch = tmp_path / "not-a-directory"
    invalid_scratch.touch()
    expected = {"logs/prepare.log", "logs/sample/trial/result.json", "results/runtime.json"}
    if not terminate:
        expected.update({"logs/trajectory.jsonl", "results/summary.json"})

    for name, tmpdir in [("unset", None), ("invalid", invalid_scratch), ("local", scratch)]:
        output = tmp_path / name
        output.mkdir()
        (output / "sandbox.sif").write_text("cached")
        marker = output / "marker"
        monkeypatch.setenv("HPC_OUTPUT_DIR", str(output))
        monkeypatch.setenv("RUN_MARKER", str(marker))
        if tmpdir is None:
            monkeypatch.delenv("TMPDIR", raising=False)
        else:
            monkeypatch.setenv("TMPDIR", str(tmpdir))
        with subprocess.Popen(["bash", str(script), str(job)]) as process:
            try:
                if terminate:
                    deadline = time.monotonic() + 10
                    while not marker.exists() and process.poll() is None:
                        assert time.monotonic() < deadline, "Harbor did not start"
                        time.sleep(0.01)
                    process.terminate()
                assert process.wait(timeout=10) == (143 if terminate else 0)
            finally:
                if process.poll() is None:
                    process.terminate()
        run_dir = Path(marker.read_text())
        if tmpdir == scratch:
            assert run_dir.parent == scratch
            assert not (output / "logs/sample").exists()
            assert not (output / "results/summary.json").exists()
        else:
            assert run_dir == output
        fetched = tmp_path / f"fetched-{name}"
        archive = fetched / "task-0/harbor-jobs.tar.gz"
        archive.parent.mkdir(parents=True)
        shutil.copyfile(output / archive.name, archive)
        unpack_run(fetched)
        assert {
            path.relative_to(fetched).as_posix()
            for path in fetched.rglob("*")
            if path.is_file() and path != archive
        } == expected
        assert list(scratch.iterdir()) == []
