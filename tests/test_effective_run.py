import fnmatch
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest
import yaml

from agentic_eval.cli import main
from agentic_eval.jobs import EffectiveRun, validate_job
from agentic_eval.launch import main as launch
from agentic_eval.launch import run_job, stage_job, unpack_run, unpack_tasks
from agentic_eval.unity import CONTROLLER_EXCLUDES, request_for
from runners.budget import Budget
from runners.interface import request_digest
from runners.unityhpc.adapter import UnityRunner

ROOT = Path(__file__).resolve().parents[1]
# campaign_contract.BASE_EXCLUDES in the Unity controller.
BASE_EXCLUDES = (
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".env",
    ".env.*",
    ".ssh",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "*.pyc",
    "*.pem",
    "*.key",
)
TASK_FILES = ("environment/.gitkeep", "instruction.md", "task.toml", "tests/.gitkeep")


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


def _opt_in(job, settings="{task_archive: true}"):
    """Ship tasks as an archive. Archives, like the controller's tar, hold files only."""
    for task in job.parent.rglob("task.toml"):
        for folder in ("environment", "tests"):
            (task.parent / folder / ".gitkeep").touch()
    with (job.parent / "runner.yaml").open("a") as runner:
        runner.write(f"unity_bundle: {settings}\n")


def _inventory(bundle):
    """A replica of the controller's inventory(), which digests what a bundle ships."""
    exclusions = (*BASE_EXCLUDES, *UnityRunner.BUNDLE_EXCLUDES)
    files, size = [], 0
    for directory, dirs, names in os.walk(bundle):
        base = Path(directory).relative_to(bundle)

        def excluded(name, base=base):
            path = str(base / name)
            return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(path, p) for p in exclusions)

        dirs[:] = sorted(d for d in dirs if not excluded(d))
        for name in [*dirs, *sorted(name for name in names if not excluded(name))]:
            path = Path(directory) / name
            assert not path.is_symlink(), path
            if path.is_file():
                assert path.stat().st_nlink == 1, f"the controller rejects hard links: {path}"
                data = path.read_bytes()
                size += len(data)
                files.append(
                    {
                        "path": str(path.relative_to(bundle)),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "size": len(data),
                        "mode": path.stat().st_mode & 0o777,
                    }
                )
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
    return {"sha256": digest.hexdigest(), "files": files, "size_bytes": size}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


@pytest.mark.parametrize("archive", [False, True], ids=["folders", "archive"])
def test_unity_bundle_holds_the_selected_tasks_the_remote_run_selects(
    job, tmp_path, monkeypatch, archive
):
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    (tmp_path / "names.txt").write_text("b\nc\nf\na\n")
    if archive:
        _opt_in(job)
    run = EffectiveRun.load(
        job, runner_config=Path("connection.yaml"), shard="1/2", task_list=Path("names.txt")
    )
    request = request_for(tmp_path, job, "probe", run=run)
    tasks = request.bundle / "experiments/sample"
    unsharded = {"a/a", "a/b", "a/c", "a/f", "b/a"}
    packed = request.bundle / "harbor-tasks.tar"
    if archive:
        assert not list(tasks.rglob("task.toml"))
        assert stat.S_IMODE(packed.stat().st_mode) == 0o644
        with tarfile.open(packed) as members:
            members = members.getmembers()
        assert [m.name for m in members] == sorted(
            f"experiments/sample/{task}/{part}" for task in unsharded for part in TASK_FILES
        )
        assert all(
            m.isfile() and m.mtime == 0 and m.uid == m.gid == 0 and m.uname == m.gname == ""
            for m in members
        )
    else:
        assert not packed.exists()
        assert {
            p.parent.relative_to(tasks).as_posix() for p in tasks.rglob("task.toml")
        } == unsharded
    for name, value in request.environment.items():
        monkeypatch.setenv(name, value)
    remote = EffectiveRun.load(request.bundle / request.argv[2])
    if archive:
        unpacked = tmp_path / "scratch/archive"
        remote = unpack_tasks(remote, packed, unpacked)
        # Only this node's shard reaches the disk.
        assert {p.parent.relative_to(unpacked).as_posix() for p in unpacked.rglob("task.toml")} == {
            "experiments/sample/a/b",
            "experiments/sample/a/f",
        }
        remote.validated_job()
    for dataset in run.validated_job().datasets:
        assert [t.name for t in remote.dataset_tasks(dataset)] == [
            t.name for t in run.dataset_tasks(dataset)
        ]

    monkeypatch.delenv("EVAL_SHARD")
    (tmp_path / "names.txt").write_text("z\n")
    run = EffectiveRun.load(job, runner_config=Path("connection.yaml"), task_list=Path("names.txt"))
    with pytest.raises(ValueError, match="experiments/sample/b is selected; drop it"):
        request_for(tmp_path, job, "probe", run=run)


def test_unity_task_archive_selects_each_dataset_like_task_folders(job, tmp_path, monkeypatch):
    job.write_text(
        "job_name: sample\nagents: [{name: oracle}]\ndatasets:\n"
        "  - {path: experiments/sample/a, task_names: [c, f]}\n"
        "  - {path: experiments/sample/a, exclude_task_names: [c, f]}\n"
        "  - {path: experiments/sample/a, n_tasks: 2}\n"
    )
    _opt_in(job)
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    (tmp_path / "names.txt").write_text("a\nc\nf\nz\n")
    run = EffectiveRun.load(
        job, runner_config=Path("connection.yaml"), shard="0/2", task_list=Path("names.txt")
    )
    request = request_for(tmp_path, job, "probe", run=run)
    for name, value in request.environment.items():
        monkeypatch.setenv(name, value)
    remote = EffectiveRun.load(request.bundle / request.argv[2])
    unpacked = tmp_path / "scratch/archive"
    remote = unpack_tasks(remote, request.bundle / "harbor-tasks.tar", unpacked)
    # Datasets that share a path keep their own filters, as with task folders.
    expected = {"datasets-0": {"c"}, "datasets-1": {"a"}, "datasets-2": {"a"}}
    assert _selected(stage_job(job, tmp_path / "folders", run=run)) == expected
    assert _selected(stage_job(job, tmp_path / "archive", run=remote)) == expected
    assert sorted(p.parent.name for p in unpacked.rglob("task.toml")) == ["a", "c"]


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


def test_unity_task_archive_is_byte_stable(job, tmp_path):
    _opt_in(job)
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    run = EffectiveRun.load(job, runner_config=Path("connection.yaml"))
    stages = []
    for run_id in ("first", "first", "second"):
        bundle = request_for(tmp_path, job, run_id, run=run).bundle
        stages.append((_sha256(bundle / "harbor-tasks.tar"), _inventory(bundle)["sha256"]))
        # File times do not reach the archive.
        os.utime(job.parent / "a/a/task.toml", (1, 1))
    assert stages[0] == stages[1] == stages[2]


def test_unity_task_archive_applies_controller_excludes(job, tmp_path, monkeypatch):
    _opt_in(job)
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    task = job.parent / "a/a"
    (task / "tests/__pycache__").mkdir()
    (task / "tests/__pycache__/x.pyc").write_bytes(b"cache")
    (task / "tests/.env").write_text("SECRET=1\n")
    (task / "id_rsa").write_text("key\n")
    # A stray archive at the root must never ship or replace the task folders.
    bogus = tmp_path / "bogus/experiments/sample/a/q"
    for part in TASK_FILES:
        (bogus / part).parent.mkdir(parents=True, exist_ok=True)
        (bogus / part).touch()
    stray = tmp_path / "harbor-tasks.tar"
    with tarfile.open(stray, "w") as packed:
        packed.add(tmp_path / "bogus/experiments", "experiments")
    shutil.rmtree(tmp_path / "bogus")

    def load():
        return EffectiveRun.load(job, runner_config=Path("connection.yaml"))

    bundle = request_for(tmp_path, job, "probe", run=load()).bundle
    with tarfile.open(bundle / "harbor-tasks.tar") as packed:
        names = packed.getnames()
    assert "experiments/sample/a/a/tests/.gitkeep" in names
    assert not [n for n in names if any(p in n for p in ("__pycache__", ".env", "id_rsa", "/q/"))]
    assert _sha256(bundle / "harbor-tasks.tar") != _sha256(stray)

    bundles = tmp_path / ".cache/unity-bundles"
    (task / "tests/link.sh").symlink_to(task / "instruction.md")
    with pytest.raises(ValueError, match="experiments/sample/a/a/tests/link.sh"):
        request_for(tmp_path, job, "probe", run=load())
    (task / "tests/link.sh").unlink()
    (task / "linked").symlink_to(task / "tests", target_is_directory=True)
    with pytest.raises(ValueError, match="experiments/sample/a/a/linked"):
        request_for(tmp_path, job, "probe", run=load())
    (task / "linked").unlink()
    # A failed build removes its scratch stage and keeps the previous one.
    assert [p.name for p in bundles.iterdir()] == ["probe"]

    runner = job.parent / "runner.yaml"
    runner.write_text(runner.read_text().replace("task_archive: true", "task_archive: false"))
    folders = request_for(tmp_path, job, "folders", run=load()).bundle
    assert not (folders / "harbor-tasks.tar").exists()

    # A local run reads the task folders, whatever sits at the root.
    (job.parent / "agent/prompts").mkdir()
    (job.parent / "agent/prompts/system.md").touch()
    harbor = tmp_path / "harbor"
    harbor.write_text(f"#!{sys.executable}\n")
    harbor.chmod(0o755)
    monkeypatch.setattr("agentic_eval.launch.shutil.which", lambda _: str(harbor))
    monkeypatch.setattr("agentic_eval.launch.post_run", lambda *_: None)
    logs = tmp_path / "output/logs"
    assert launch([str(job), "--jobs-dir", str(logs), "--staging-dir", str(tmp_path / "s")]) == 0
    assert _selected(tmp_path / "s/job.yaml") == {
        "datasets-0": {"a", "b", "c", "f", "z"},
        "datasets-1": {"a"},
    }


def test_unity_bundle_settings_stay_out_of_the_request_environment(job, tmp_path, monkeypatch):
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    variant = tmp_path / "variant.yaml"
    variant.write_text("runner: {walltime_seconds: 120}\n")
    runner = UnityRunner(
        ROOT / "src/runners/unityhpc/connections/config.yaml",
        Budget(tmp_path / "budget.json", gpu_hours=None, cpu_hours=None),
    )

    def load(variant=variant):
        return EffectiveRun.load(job, variant=variant, runner_config=Path("connection.yaml"))

    before = load()
    plain = load(None).environment
    submitted = request_for(tmp_path, job, "probe", run=before)
    declaration = runner.declaration(submitted)
    manifest = _inventory(submitted.bundle)
    # Opt in with a new runner.yaml. The stage holds a copy of the old file, so the
    # manifest that fetch attests does not change.
    settings = job.parent / "runner.yaml"
    replacement = job.parent / "runner.yaml.new"
    replacement.write_text(settings.read_text() + "unity_bundle: {task_archive: true}\n")
    replacement.replace(settings)
    after = load()
    assert after.runner["unity_bundle"] == {"task_archive": True}
    assert after.environment == before.environment
    assert load(None).environment == plain
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("runner: {walltime_seconds: 120, unity_bundle: {task_archive: false}}\n")
    assert load(overlay).environment == before.environment

    # .cache/rag-expansion/fetch-staged-unity.py reuses the submitted stage this way.
    calls = []

    def existing_bundle(run, _job, run_id):
        calls.append(run_id)
        path = run.root / ".cache/unity-bundles" / run_id
        assert (path / run.path.relative_to(run.root)).is_file()
        return path

    monkeypatch.setattr("agentic_eval.unity.stage_bundle", existing_bundle)
    fetched = request_for(tmp_path, job, "probe", run=after)
    assert calls == ["probe"]
    assert runner.declaration(fetched) == declaration
    assert request_digest(fetched) == request_digest(submitted)
    assert list(submitted.bundle.rglob("task.toml"))
    assert _inventory(submitted.bundle) == manifest


def test_unity_dataset_files_follow_the_selected_task_metadata(job, tmp_path):
    experiment = job.parent
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    for task in experiment.rglob("task.toml"):
        benchmark = "b" if task.parent.name == "b" else "a"
        task.write_text(f'[metadata]\nbenchmark = "{benchmark}"\n')
    resources = experiment / "resources"
    resources.mkdir()
    for name in ("a.bin", "b.bin", "c.bin", "shared.bin"):
        (resources / name).write_text(name)
    with (experiment / "runner.yaml").open("a") as runner:
        runner.write(
            "unity_bundle:\n  dataset_files:\n    a: [resources/a.bin]\n"
            "    b: [resources/b.bin]\n    c: [resources/c.bin]\n"
        )

    def shipped(names=None):
        (tmp_path / "names.txt").write_text(names or "")
        run = EffectiveRun.load(
            job,
            runner_config=Path("connection.yaml"),
            task_list=Path("names.txt") if names else None,
        )
        bundle = request_for(tmp_path, job, "probe", run=run).bundle
        return {p.name for p in (bundle / "experiments/sample/resources").iterdir()}

    assert shipped() == {"a.bin", "b.bin", "shared.bin"}
    # Ownership follows task metadata, not folders: b/a is an "a" task.
    assert shipped("a\nc\n") == {"a.bin", "shared.bin"}
    # A file no selected task needs may be missing.
    (resources / "c.bin").unlink()
    assert shipped() == {"a.bin", "b.bin", "shared.bin"}
    task = experiment / "a/z/task.toml"
    task.write_text('[metadata]\nbenchmark = "other"\n')
    with pytest.raises(ValueError, match="missing files: experiments/sample/resources/c.bin"):
        shipped()
    (resources / "c.bin").write_text("c")
    assert shipped() == {"a.bin", "b.bin", "c.bin", "shared.bin"}
    task.write_text("[metadata]\n")
    assert shipped() == {"a.bin", "b.bin", "c.bin", "shared.bin"}
    task.write_text('[metadata]\nbenchmark = "a"\n')
    assert shipped() == {"a.bin", "b.bin", "shared.bin"}


def test_unity_stage_prunes_controller_exclusions_without_changing_the_manifest(job, tmp_path):
    assert CONTROLLER_EXCLUDES == BASE_EXCLUDES
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    for path in (
        "experiments/sample/output/run/result.json",
        "experiments/sample/tools/__pycache__/helper.cpython-312.pyc",
        "experiments/sample/tools/helper.py",
        "experiments/sample/sandbox/sandbox.sif",
        "experiments/sample/.env",
        "experiments/sample/a/a/tests/__pycache__/x.pyc",
        "src/runners/unityhpc/connections/local.yaml",
        "artifacts/large.bin",
        "notes/kept.md",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(path)
    (tmp_path / "AGENT.md").write_text("guide")
    (tmp_path / "AGENTS.md").symlink_to("AGENT.md")
    run = EffectiveRun.load(job, runner_config=Path("connection.yaml"))
    bundle = request_for(tmp_path, job, "probe", run=run).bundle
    linked = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if not p.is_dir()}
    assert "notes/kept.md" in linked and "experiments/sample/tools/helper.py" in linked
    assert (
        not {
            "AGENTS.md",
            "experiments/sample/output/run/result.json",
            "experiments/sample/sandbox/sandbox.sif",
            "src/runners/unityhpc/connections/local.yaml",
        }
        & linked
    )
    # The walk before pruning copied everything but .git, .venv, .cache.
    unpruned = tmp_path / ".cache/unpruned"
    for directory, dirs, names in os.walk(tmp_path):
        dirs[:] = [name for name in dirs if name not in (".git", ".venv", ".cache")]
        target = unpruned / Path(directory).relative_to(tmp_path)
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copy2(Path(directory) / name, target / name, follow_symlinks=False)
    assert _inventory(bundle) == _inventory(unpruned)


def test_unity_stage_copies_files_and_never_hard_links_them(job, tmp_path):
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    tool = job.parent / "tools/run.sh"
    tool.parent.mkdir()
    tool.write_text("echo run\n")
    tool.chmod(0o750)
    # A tree file that already has a second link still ships as a single-link copy.
    os.link(tool, tmp_path / "run-alias.sh")
    run = EffectiveRun.load(job, runner_config=Path("connection.yaml"))
    bundle = request_for(tmp_path, job, "probe", run=run).bundle
    files = [path for path in bundle.rglob("*") if path.is_file()]
    assert bundle / "experiments/sample/tools/run.sh" in files
    assert bundle / "run-alias.sh" in files
    for path in files:
        source = tmp_path / path.relative_to(bundle)
        assert path.stat().st_nlink == 1, path
        assert path.read_bytes() == source.read_bytes(), path
        assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(source.stat().st_mode), path
    manifest = _inventory(bundle)
    # A later in-place edit of the tree does not change the stage.
    tool.write_text("echo changed\n")
    assert _inventory(bundle) == manifest
    # A symlink stays a symlink, so the controller still rejects it.
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes/guide.md").symlink_to("../pyproject.toml")
    bundle = request_for(tmp_path, job, "probe", run=run).bundle
    assert os.readlink(bundle / "notes/guide.md") == "../pyproject.toml"


def test_oversize_bundle_stops_before_copying_large_files(job, tmp_path, monkeypatch):
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    large = tmp_path / "large.bin"
    large.write_bytes(bytes(4097))
    monkeypatch.setattr("agentic_eval.unity.MAX_BUNDLE_BYTES", 4096)
    copy = shutil.copy2

    def limited_copy(source, target, **kwargs):
        if source == large:
            raise OSError("not enough disk space")
        return copy(source, target, **kwargs)

    monkeypatch.setattr(shutil, "copy2", limited_copy)
    with pytest.raises(ValueError, match="over the controller limit"):
        request_for(tmp_path, job, "probe", runner_config=Path("connection.yaml"))
    assert not list((tmp_path / ".cache/unity-bundles").iterdir())


def test_unity_bundle_over_the_controller_limit_fails_before_submit(job, tmp_path, monkeypatch):
    _opt_in(job)
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    run = EffectiveRun.load(job, runner_config=Path("connection.yaml"))
    bundle = request_for(tmp_path, job, "probe", run=run).bundle
    size = _inventory(bundle)["size_bytes"]
    monkeypatch.setattr("agentic_eval.unity.MAX_BUNDLE_BYTES", size - 1)
    with pytest.raises(ValueError, match="over the controller limit"):
        request_for(tmp_path, job, "probe", run=run)
    assert [p.name for p in bundle.parent.iterdir()] == ["probe"]
    monkeypatch.setattr("agentic_eval.unity.MAX_BUNDLE_BYTES", size)
    request_for(tmp_path, job, "probe", run=run)


def test_unity_stage_keeps_the_layout_it_was_submitted_with(job, tmp_path):
    _opt_in(job, "")
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    runner = job.parent / "runner.yaml"
    settings = runner.read_text()

    def stage(run_id, archive):
        runner.write_text(settings + f"  task_archive: {str(archive).lower()}\n")
        run = EffectiveRun.load(job, runner_config=Path("connection.yaml"))
        return request_for(tmp_path, job, run_id, run=run).bundle

    folders = stage("old", False)
    with pytest.raises(ValueError, match="holds task folders, but this run ships a task archive"):
        stage("old", True)
    assert list(folders.rglob("task.toml")) and not (folders / "harbor-tasks.tar").exists()
    packed = stage("new", True)
    with pytest.raises(ValueError, match="submitted with that layout with fetch-staged-unity.py"):
        stage("new", False)
    assert (packed / "harbor-tasks.tar").is_file()
    assert stage("new", True) == packed


@pytest.mark.parametrize("scratch", [True, False], ids=["node-local", "no-tmpdir"])
def test_unity_task_archive_runs_from_a_read_only_bundle(job, tmp_path, monkeypatch, scratch):
    experiment = job.parent
    prompt = experiment / "agent/prompts/system.md"
    prompt.parent.mkdir()
    prompt.touch()
    (experiment / "sandbox").mkdir()
    (experiment / "sandbox/sandbox.def").touch()
    for task in experiment.rglob("task.toml"):
        task.write_text('[environment]\ndocker_image = "sandbox.sif"\n')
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
    _opt_in(job)
    (tmp_path / "connection.yaml").write_text("max_attempts: 1\n")
    (tmp_path / "names.txt").write_text("b\nc\nf\na\n")
    run = EffectiveRun.load(
        job, runner_config=Path("connection.yaml"), shard="1/2", task_list=Path("names.txt")
    )
    request = request_for(tmp_path, job, "probe", run=run)
    # The controller ships a read-only copy. Never chmod the stage: modes are in its manifest.
    source = tmp_path / ".cache/source"
    shutil.copytree(request.bundle, source)
    shutil.copyfile(ROOT / "src/runners/unityhpc/jobs/task.sh", source / "task.sh")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python3"
    python.write_text(f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o755)
    harbor = bin_dir / "harbor"
    harbor.write_text(
        f"#!{sys.executable}\n"
        "import json, os, re, stat, sys, yaml\nfrom pathlib import Path\n"
        "config = Path(sys.argv[sys.argv.index('--config') + 1])\n"
        "staged = {}\n"
        "for dataset in yaml.safe_load(config.read_text())['datasets']:\n"
        "    path = Path(dataset['path'])\n"
        "    staged[path.name] = sorted(task.name for task in path.iterdir())\n"
        "    for task in path.iterdir():\n"
        "        image = re.search(r'docker_image = \"(.+)\"', (task / 'task.toml').read_text())\n"
        "        assert Path(image[1]).is_absolute() and Path(image[1]).is_file()\n"
        "        assert all(p.stat().st_mode & stat.S_IWUSR for p in task.rglob('*'))\n"
        "staged['scratch'] = sorted(p.name for p in config.parent.iterdir())\n"
        "staged['output'] = sorted(p.name for p in Path(os.environ['HPC_OUTPUT_DIR']).iterdir())\n"
        "Path(os.environ['RUN_MARKER']).write_text(json.dumps(staged))\n"
    )
    harbor.chmod(0o755)
    output = tmp_path / "output"
    output.mkdir()
    (output / "sandbox.sif").write_text("cached")
    # A launch killed before its cleanup leaves an unpacked archive. task.sh removes it.
    (output / "task-archive-killed/experiments").mkdir(parents=True)
    work = tmp_path / "scratch"
    work.mkdir()
    marker = tmp_path / "marker.json"
    env = {
        **os.environ,
        **request.environment,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HPC_OUTPUT_DIR": str(output),
        "RUN_MARKER": str(marker),
    }
    for name in ("EVAL_RUNTIME_ROOT", "EVAL_MODEL_SERVER_MODE", "SLURM_JOB_ID", "TMPDIR"):
        env.pop(name, None)
    if scratch:
        env["TMPDIR"] = str(work)
    subprocess.run(["chmod", "-R", "a-w", str(source)], check=True)
    try:
        subprocess.run(
            ["bash", str(source / "task.sh"), str(source / request.argv[2])],
            env=env,
            check=True,
            timeout=60,
        )
    finally:
        subprocess.run(["chmod", "-R", "u+w", str(source)], check=True)
    staged = json.loads(marker.read_text())
    assert staged.pop("datasets-0") == ["b", "f"]
    # The unpacked archive is gone before Harbor starts.
    assert staged.pop("scratch") == ["datasets-0", "job.yaml"]
    archives = [name for name in staged.pop("output") if name.startswith("task-archive")]
    assert archives == ["task-archive-killed"]
    assert staged == {}
    assert list(work.iterdir()) == []
    assert not list(output.glob("task-archive*"))


def test_unity_bundle_omits_unrelated_private_experiments(job, tmp_path):
    private = tmp_path / "experiments/private"
    (private / "other/resources").mkdir(parents=True)
    (private / "other/resources/corpus").write_text("unrelated")
    (private / "other/results").mkdir()
    (private / "other/results/metrics.json").touch()
    connection = tmp_path / "connection.yaml"
    connection.write_text("max_attempts: 1\n")
    bundle = request_for(tmp_path, job, "public", connection).bundle
    assert not (bundle / "experiments/private").exists()


def test_unity_bundle_keeps_selected_private_inputs_only(job, tmp_path):
    private = tmp_path / "experiments/private"
    project = private / "chosen"
    project.mkdir(parents=True)
    (job.parent / "a").rename(project / "tasks")
    job.write_text(
        job.read_text().replace("experiments/sample/a", "experiments/private/chosen/tasks")
    )
    for folder in ("chosen/resources", "chosen/judge", "chosen/output", "other/resources"):
        (private / folder).mkdir(parents=True)
        (private / folder / "file").write_text("example")
    connection = tmp_path / "connection.yaml"
    connection.write_text("max_attempts: 1\n")
    bundle = request_for(tmp_path, job, "private", connection).bundle / "experiments/private"
    assert (bundle / "chosen/tasks/z/task.toml").is_file()
    assert (bundle / "chosen/resources/file").is_file()
    assert (bundle / "chosen/judge/file").is_file()
    assert not (bundle / "chosen/output").exists()
    assert not (bundle / "other").exists()
