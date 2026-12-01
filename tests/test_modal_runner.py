import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from agentic_eval.jobs import validate_experiment
from agentic_eval.launch import harbor_command
from runners.budget import Budget
from runners.discovery import load_runner
from runners.interface import ExecutionConflictError, ExecutionNotFoundError
from runners.modalcloud.adapter import ModalRunner, build_bundle, load_runner_yaml
from runners.modalcloud.environment import ModalRunEnvironment
from runners.modalcloud.jobs.task import gpu_attestation, server_command

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "src/runners/modalcloud/connections/config.yaml"
JOB = ROOT / "experiments/modal-starter-experiment/job.yaml"
UNLIMITED = {"gpu_hours": None, "cpu_hours": None}


class FakeModal:
    """The ModalAPI surface, kept in memory."""

    def __init__(self):
        self.records, self.files, self.spawns, self.states = {}, {}, [], {}
        self.deploys = 0
        self.cancelled = None

    def get(self, identity):
        return copy.deepcopy(self.records.get(identity))

    def claim(self, identity, record):
        if identity in self.records:
            return False
        self.records[identity] = copy.deepcopy(record)
        return True

    def put(self, identity, record):
        self.records[identity] = copy.deepcopy(record)

    def upload(self, files):
        self.files.update(files)

    def read(self, path):
        return self.files.get(path)

    def deploy(self):
        self.deploys += 1

    def spawn(self, options, arguments):
        self.spawns.append((options, arguments))
        return f"fc-{len(self.spawns)}"

    def call_state(self, call_id):
        return self.states.get(call_id, "running")

    def cancel(self, call_id, tags):
        self.cancelled = (call_id, tags)
        return 0


def _runner(tmp_path, fake=None):
    fake = fake or FakeModal()
    budget = Budget(tmp_path / "budget.json", **UNLIMITED)
    return ModalRunner(CONFIG, budget, fake), fake


def _finish(fake, run_id, exit_code=0, files=None):
    files = files or {"harbor-jobs.tar.gz": b"archive", ".controller/hardware-1.json": b"{}"}
    for name, data in files.items():
        fake.files[f"runs/{run_id}/output/{name}"] = data
    record = {
        "exit_code": exit_code,
        "started_at": 100.0,
        "finished_at": 160.0,
        "elapsed_seconds": 60,
        "function_call_id": "fc-1",
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "missing": [],
    }
    fake.files[f"runs/{run_id}/output/exit.json"] = json.dumps(record).encode()


def test_registry_loads_the_modal_runner():
    assert isinstance(load_runner(ROOT, "modal", CONFIG), ModalRunner)


def test_request_uses_the_experiment_model_server_gpu(tmp_path):
    runner, _ = _runner(tmp_path)
    request = runner.request_for(ROOT, JOB, "modal-001")
    assert request.argv == (
        "python",
        "src/runners/modalcloud/jobs/task.py",
        "experiments/modal-starter-experiment/job.yaml",
    )
    assert request.hardware["gpu_count"] == 1
    assert request.hardware["gpu_type"] == "A10G"
    assert request.environment["EVAL_MODAL_APP"] == "agentic-eval"
    assert request.walltime_seconds == 3600


def test_modal_request_validates_variant_dataset_instead_of_base_dataset(tmp_path):
    from tempfile import NamedTemporaryFile

    from agentic_eval.jobs import EffectiveRun

    runner, _ = _runner(tmp_path)
    config = yaml.safe_load(JOB.read_text())
    variant = tmp_path / "variant.yaml"
    variant.write_text(yaml.safe_dump({"job": {"datasets": config["datasets"]}}))
    config["datasets"] = [{"path": "experiments/modal-starter-experiment/tasks/missing"}]
    with NamedTemporaryFile(mode="w", suffix=".yaml", dir=JOB.parent) as base:
        base.write(yaml.safe_dump(config))
        base.flush()
        job = Path(base.name)
        run = EffectiveRun.load(job, variant=variant, runner_name="modal")
        request = runner.request_for(ROOT, job, "modal-variant", run=run)
    assert json.loads(request.environment["EVAL_JOB_CONFIG"])["datasets"] == run.job["datasets"]


def test_bundle_is_byte_stable_and_holds_only_the_project_and_experiment(tmp_path):
    import io
    import tarfile

    first, digest, count = build_bundle(ROOT, JOB)
    second, again, _ = build_bundle(ROOT, JOB)
    assert first == second and digest == again
    names = tarfile.open(fileobj=io.BytesIO(first)).getnames()
    assert len(names) == count
    assert "experiments/modal-starter-experiment/job.yaml" in names
    assert "src/runners/modalcloud/jobs/task.py" in names
    assert "uv.lock" in names
    assert not any(name.startswith("experiments/unityhpc-starter-experiment") for name in names)
    assert not any("/output/" in name or "__pycache__" in name for name in names)


def test_bundle_rejects_a_dataset_outside_the_experiment(tmp_path):
    job = ROOT / "experiments/modal-starter-experiment/outside.yaml"
    config = yaml.safe_load(JOB.read_text())
    config["datasets"] = [{"path": "experiments/unityhpc-starter-experiment/tasks/humaneval"}]
    job.write_text(yaml.safe_dump(config))
    try:
        with pytest.raises(ValueError, match="only the experiment folder"):
            build_bundle(ROOT, job)
    finally:
        job.unlink()


def test_submit_is_idempotent_and_rejects_a_changed_request(tmp_path):
    runner, fake = _runner(tmp_path)
    request = runner.request_for(ROOT, JOB, "modal-001")
    assert runner.submit(request)["state"] == "running"
    assert runner.submit(request)["state"] == "running"
    assert len(fake.spawns) == 1
    options, arguments = fake.spawns[0]
    assert options == {"cpu": 2.0, "memory": 4096, "timeout": 3600 + 600, "retries": 0}
    assert arguments["argv"] == list(request.argv)
    assert "runs/modal-001/bundle.tar.gz" in fake.files
    changed = runner.request_for(ROOT, JOB, "modal-001", walltime_seconds=1200)
    with pytest.raises(ExecutionConflictError):
        runner.submit(changed)
    assert len(fake.spawns) == 1


def test_interrupted_submit_spawns_once_on_retry(tmp_path):
    runner, fake = _runner(tmp_path)
    request = runner.request_for(ROOT, JOB, "modal-001")
    fake.spawn = lambda options, arguments: (_ for _ in ()).throw(ConnectionError("lost"))
    with pytest.raises(ConnectionError):
        runner.submit(request)
    assert "call_id" not in fake.records["modal-001"]
    del fake.spawn
    runner.submit(request)
    assert fake.records["modal-001"]["call_id"] == "fc-1"
    assert len(fake.spawns) == 1


@pytest.mark.parametrize(
    "exit_code,cancelled,state",
    [(0, False, "completed"), (1, False, "failed"), (1, True, "cancelled"), (0, True, "completed")],
)
def test_status_reads_the_exit_record(tmp_path, exit_code, cancelled, state):
    runner, fake = _runner(tmp_path)
    runner.submit(runner.request_for(ROOT, JOB, "modal-001"))
    if cancelled:
        fake.records["modal-001"]["cancelled"] = True
    _finish(fake, "modal-001", exit_code)
    status = runner.status("modal-001")
    assert status["state"] == state
    assert status["tasks"][0]["job_id"] == "fc-1"


def test_status_of_an_unknown_run_is_not_found(tmp_path):
    runner, _ = _runner(tmp_path)
    with pytest.raises(ExecutionNotFoundError):
        runner.status("absent")


def test_cancel_marks_the_run_and_stops_its_tagged_sandboxes(tmp_path):
    runner, fake = _runner(tmp_path)
    runner.submit(runner.request_for(ROOT, JOB, "modal-001"))
    fake.states["fc-1"] = "failed"
    assert runner.cancel("modal-001")["state"] == "cancelled"
    assert fake.cancelled == ("fc-1", {"agentic-eval.run": "modal-001"})


def test_attest_matches_only_the_recorded_request_and_source(tmp_path):
    runner, _ = _runner(tmp_path)
    request = runner.request_for(ROOT, JOB, "modal-001")
    observation = runner.submit(request)
    assert runner.attest(request, observation)["matched"] is True
    other = runner.request_for(ROOT, JOB, "modal-001", walltime_seconds=1200)
    assert runner.attest(other, observation)["matched"] is False


def test_modal_attestation_uses_the_uploaded_bundle_after_source_edits(tmp_path, monkeypatch):
    from tempfile import TemporaryDirectory

    runner, fake = _runner(tmp_path)
    request = runner.request_for(ROOT, JOB, "modal-001")
    read_record = fake.get
    with TemporaryDirectory(dir=JOB.parent / "agent") as directory:
        edited = Path(directory) / "test-edit.md"

        def edit_after_packaging(identity):
            edited.write_text("changed during submit\n")
            return read_record(identity)

        monkeypatch.setattr(fake, "get", edit_after_packaging)
        observation = runner.submit(request)
        monkeypatch.setattr(fake, "get", read_record)
        bundle_path = "runs/modal-001/bundle.tar.gz"
        source = hashlib.sha256(fake.files[bundle_path]).hexdigest()
        assert observation["spec"]["bundle_manifest"]["sha256"] == source
        assert fake.spawns[0][1]["expected_bundle_sha256"] == source
        edited.write_text("changed after submit\n")
        assert runner.attest(request, observation)["matched"] is True

    _finish(fake, "modal-001")
    exit_path = "runs/modal-001/output/exit.json"
    exit_record = json.loads(fake.files[exit_path])
    assert runner.attest(request, runner.status(request.id))["matched"] is False
    exit_record["bundle_sha256"] = "0" * 64
    fake.files[exit_path] = json.dumps(exit_record).encode()
    assert runner.attest(request, runner.status(request.id))["matched"] is False
    exit_record["bundle_sha256"] = source
    fake.files[exit_path] = json.dumps(exit_record).encode()
    attestation = runner.attest(request, runner.status(request.id))
    assert attestation["matched"] and attestation["executed_source_sha256"] == source
    fake.files[bundle_path] = b"different bundle"
    assert runner.attest(request, runner.status(request.id))["matched"] is False


def test_fetch_verifies_digests_and_settles_the_budget(tmp_path):
    runner, fake = _runner(tmp_path)
    runner.submit(runner.request_for(ROOT, JOB, "modal-001"))
    _finish(fake, "modal-001")
    receipts = runner.fetch("modal-001", tmp_path / "out")
    assert sorted(r["path"] for r in receipts) == [
        ".controller/hardware-1.json",
        "harbor-jobs.tar.gz",
    ]
    assert (tmp_path / "out/evaluation/harbor-jobs.tar.gz").read_bytes() == b"archive"
    ledger = json.loads((tmp_path / "budget.json").read_text())["modal-001"]
    assert ledger["gpu_seconds"] == 60 and ledger["settlement"]["evidence"]["backend"] == "modal"
    fake.files["runs/modal-001/output/harbor-jobs.tar.gz"] = b"changed"
    with pytest.raises(ValueError, match="differs"):
        runner.fetch("modal-001", tmp_path / "again")


def test_fetch_before_exit_returns_nothing(tmp_path):
    runner, _ = _runner(tmp_path)
    runner.submit(runner.request_for(ROOT, JOB, "modal-001"))
    assert runner.fetch("modal-001", tmp_path / "out") == []


def test_orchestrator_keeps_exit_record_when_command_times_out_without_artifacts(
    tmp_path, monkeypatch
):
    import sys
    import tarfile
    from types import SimpleNamespace

    from runners.modalcloud import app

    run = tmp_path / "volume/runs/modal-001"
    run.mkdir(parents=True)
    script = tmp_path / "entry.py"
    script.write_text("import time\ntime.sleep(10)\n")
    with tarfile.open(run / "bundle.tar.gz", "w:gz") as archive:
        archive.add(script, arcname=script.name)
    volume = SimpleNamespace(reload=lambda: None, commit=lambda: None)
    monkeypatch.setattr(app.modal.Volume, "from_name", lambda _name: volume)
    monkeypatch.setattr(app.modal, "current_function_call_id", lambda: "local-smoke")
    monkeypatch.setattr(app, "RUNS", tmp_path / "volume")
    monkeypatch.setattr(app, "REPO", tmp_path / "repo")
    monkeypatch.setattr(app, "OUTPUT", tmp_path / "output")
    result = app.orchestrate.local(
        "modal-001",
        [sys.executable, script.name],
        ["harbor-jobs.tar.gz"],
        {},
        1,
        "fixture",
    )
    assert result["exit_code"] == 124 and result["timed_out"] is True
    assert result["files"] == {} and result["missing"] == ["harbor-jobs.tar.gz"]
    assert json.loads((run / "output/exit.json").read_text()) == result


def test_plan_rejects_walltime_beyond_the_modal_limit(tmp_path):
    runner, _ = _runner(tmp_path)
    request = runner.request_for(ROOT, JOB, "modal-001", walltime_seconds=90000)
    with pytest.raises(ValueError, match="Modal limit"):
        runner.plan(request)


def test_runner_yaml_requires_command_placeholders(tmp_path):
    runner = yaml.safe_load((JOB.parent / "runner.yaml").read_text())
    runner["model_server"]["command"] = "vllm serve fixed-model"
    (tmp_path / "runner.yaml").write_text(yaml.safe_dump(runner))
    with pytest.raises(ValueError, match="placeholders|must include"):
        load_runner_yaml(tmp_path)


SERVER = {
    "gpu": "A10G",
    "gpu_count": 1,
    "gpu_names": ["NVIDIA A10G", "NVIDIA A10"],
    "gpu_memory_mb": 23028,
    "gpu_memory_tolerance_mb": 512,
}


@pytest.mark.parametrize(
    "rows,verified",
    [
        (["NVIDIA A10, 23028"], True),
        (["NVIDIA A10G, 23028"], True),
        (["NVIDIA L4, 23034"], False),
        (["NVIDIA A10G, 16000"], False),
        (["NVIDIA A10G, 23028", "NVIDIA A10G, 23028"], False),
        ([], False),
    ],
)
def test_model_server_gpu_attestation(rows, verified):
    assert gpu_attestation(rows, SERVER)["verified"] is verified


def test_modal_environment_skips_token_preflight_inside_a_function(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    ModalRunEnvironment.preflight()
    monkeypatch.delenv("MODAL_IS_REMOTE")
    with pytest.raises(SystemExit):
        ModalRunEnvironment.preflight()


def test_modal_job_gets_no_singularity_resolver_mount(tmp_path, monkeypatch):
    monkeypatch.setattr("agentic_eval.launch.shutil.which", lambda name: "/bin/harbor")
    modal = harbor_command(JOB, tmp_path, None)
    assert modal[modal.index("--env") + 1] == ("runners.modalcloud.environment:ModalRunEnvironment")
    assert "--mounts" not in modal
    assert "--ak" not in modal
    unity = harbor_command(
        ROOT / "experiments/unityhpc-starter-experiment/job.yaml", tmp_path, None
    )
    assert "/etc/resolv.conf" in unity[unity.index("--mounts") + 1]


def test_modal_experiment_uses_a_dockerfile_sandbox():
    validate_experiment(JOB)
    tasks = sorted(p.parent.name for p in (JOB.parent / "tasks/starter").glob("*/task.toml"))
    assert tasks == ["HumanEval_2", "HumanEval_23", "cpu-probe", "gpu-probe"]
    server = yaml.safe_load((JOB.parent / "runner.yaml").read_text())["model_server"]
    gpu_task = (JOB.parent / "tasks/starter/gpu-probe/task.toml").read_text()
    assert f'gpu_types = ["{server["gpu"]}"]' in gpu_task


def test_server_command_keeps_json_flag_values():
    server = yaml.safe_load((JOB.parent / "runner.yaml").read_text())["model_server"]
    command = server_command(server, "Qwen/Qwen3-0.6B")
    assert command.startswith("vllm serve Qwen/Qwen3-0.6B ")
    assert "--port 8000" in command and "--max-model-len 32768" in command
    assert "'{\"enable_thinking\": false}'" in command
    assert "{model}" not in command


def test_cli_plans_modal_with_the_task_selection(capsys):
    from agentic_eval.cli import main

    args = ["plan", str(JOB), "--run-id", "modal-plan", "--runner", "modal"]
    assert main(args) == 0
    assert "'function': 'orchestrate'" in capsys.readouterr().out
    assert main([*args, "--shard", "0/2"]) == 0
    assert "'EVAL_SHARD': '0/2'" in capsys.readouterr().out


def test_bundle_holds_the_task_list_selected_tasks_and_variant_paths(tmp_path, monkeypatch):
    import io
    import tarfile
    from tempfile import NamedTemporaryFile

    from agentic_eval.jobs import EffectiveRun

    config = yaml.safe_load(JOB.read_text())
    runner = {"bundle_paths": ["experiments/unityhpc-starter-experiment/agent"]}
    with NamedTemporaryFile(mode="w", dir=ROOT) as selection:
        selection.write("HumanEval_2\n")
        selection.flush()
        task_list = Path(selection.name).relative_to(ROOT).as_posix()
        payload, _, _ = build_bundle(ROOT, JOB, config=config, runner=runner, task_list=task_list)
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        names = archive.getnames()
        archive.extractall(tmp_path, filter="data")
    tasks = {name.split("/")[4] for name in names if "/tasks/starter/" in name}
    assert tasks == {"HumanEval_2"}
    assert "experiments/unityhpc-starter-experiment/agent/agent-config.yaml" in names
    assert not any(name.endswith("connections/local.yaml") for name in names)
    monkeypatch.setenv("EVAL_TASK_LIST", task_list)
    remote = EffectiveRun.load(tmp_path / JOB.relative_to(ROOT), runner_name="modal")
    job = remote.validated_job()
    assert [task.name for task in remote.dataset_tasks(job.datasets[0])] == ["HumanEval_2"]


def test_submit_receipt_records_the_modal_runner(tmp_path):
    from agentic_eval.unity import SUBMIT_ARGS, submission_for

    submission = submission_for(ROOT, "modal-receipt", job=JOB, runner="modal")
    assert submission.arguments["runner"] == "modal"
    assert submission.arguments["runner_config"] == CONFIG.relative_to(ROOT).as_posix()
    receipt = tmp_path / SUBMIT_ARGS
    receipt.parent.mkdir()
    receipt.write_text(json.dumps(submission.arguments))
    with pytest.raises(ValueError, match="runner conflicts"):
        submission_for(ROOT, "modal-receipt", output=tmp_path, runner="unityhpc")
    assert submission_for(ROOT, "modal-receipt", output=tmp_path, runner="modal").request.id


class _Server:
    """A model server sandbox stub whose poll reports an exit after `alive` checks."""

    def __init__(self, alive: int, object_id: str = "sb-test"):
        self.alive, self.object_id, self.returncode = alive, object_id, None

    def poll(self):
        if self.alive > 0:
            self.alive -= 1
            return None
        self.returncode = 137
        return 137


def test_supervise_returns_harbor_exit_while_the_server_lives():
    import sys

    from runners.modalcloud.jobs.task import supervise

    status, lost = supervise([sys.executable, "-c", "raise SystemExit(3)"], {}, _Server(99), 0.05)
    assert (status, lost) == (3, None)


def test_supervise_stops_harbor_when_the_server_exits():
    import sys
    import time

    from runners.modalcloud.jobs.task import supervise

    started = time.time()
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    status, alive_at = supervise(command, {}, _Server(1), 0.05)
    assert status is None and started <= alive_at <= time.time()
    assert time.time() - started < 30


def _trial(logs: Path, name: str, finished: str, error: bool) -> Path:
    trial = logs / "job" / name
    trial.mkdir(parents=True)
    exception = {"exception_type": "RuntimeError"} if error else None
    (trial / "result.json").write_text(
        json.dumps({"finished_at": finished, "exception_info": exception})
    )
    return trial


def test_discard_failed_since_keeps_results_from_before_the_server_loss(tmp_path):
    from datetime import datetime

    from runners.modalcloud.jobs.task import discard_failed_since

    since = datetime.fromisoformat("2026-11-30T12:33:00Z").timestamp()
    kept = [
        _trial(tmp_path, "scored-before", "2026-11-30T12:32:00Z", False),
        _trial(tmp_path, "failed-before", "2026-11-30T12:32:59Z", True),
        _trial(tmp_path, "scored-after", "2026-11-30T12:33:05Z", False),
    ]
    lost = _trial(tmp_path, "failed-after", "2026-11-30T12:33:06Z", True)
    assert discard_failed_since(tmp_path, since) == ["failed-after"]
    assert all(path.is_dir() for path in kept) and not lost.exists()


def _orchestrate(tmp_path, monkeypatch, restarts: int, outcomes: list):
    """Run task.run with stub servers; outcomes are the supervise results in order."""
    from datetime import datetime
    from types import SimpleNamespace

    from runners.modalcloud.jobs import task

    experiment = tmp_path / "experiment"
    experiment.mkdir()
    job = experiment / "job.yaml"
    job.write_text("{}\n")
    output = tmp_path / "output"
    runner = {"walltime_seconds": 60, "model_server": {"mode": "modal", "restarts": restarts}}
    monkeypatch.setenv("EVAL_RUNNER_CONFIG", json.dumps(runner))
    monkeypatch.setenv("EVAL_AGENT_CONFIG", json.dumps({"model": "m"}))
    monkeypatch.setenv("EVAL_MODAL_APP", "app")
    monkeypatch.setenv("EVAL_RUN_ID", "run-1")
    monkeypatch.setattr(task.modal.App, "lookup", lambda *a, **k: SimpleNamespace(app_id="ap"))
    monkeypatch.setattr(task, "_terminate_tagged", lambda app, tags: 0)
    monkeypatch.setattr(task, "_stop", lambda sandbox, log: None)
    calls = {"serve": [], "supervise": [], "post_run": 0}

    def serve(app, server, agent, tags, walltime, out, index):
        calls["serve"].append(index)
        return _Server(0, f"sb-{index}"), f"https://server-{index}", f"key-{index}"

    def supervise(command, env, sandbox):
        calls["supervise"].append(env["OPENAI_BASE_URL"])
        outcome = outcomes[len(calls["supervise"]) - 1]
        if outcome[0] is None:
            logs = output / "logs"
            _trial(logs, "scored", "2026-11-30T12:32:00Z", False)
            _trial(logs, "lost", "2026-11-30T12:33:06Z", True)
            sandbox.poll()
            return None, datetime.fromisoformat("2026-11-30T12:33:00Z").timestamp()
        return outcome

    def post_run(experiment_dir, run_dir):
        calls["post_run"] += 1

    monkeypatch.setattr(task, "serve", serve)
    monkeypatch.setattr(task, "supervise", supervise)
    monkeypatch.setattr(task, "post_run", post_run)
    return task.run(job, output), calls, output


def test_orchestrator_restarts_a_lost_server_and_reruns_only_failed_trials(tmp_path, monkeypatch):
    status, calls, output = _orchestrate(tmp_path, monkeypatch, 1, [(None, None), (0, None)])
    assert status == 0 and calls["serve"] == [1, 2]
    assert calls["supervise"] == ["https://server-1/v1", "https://server-2/v1"]
    assert (output / "logs/job/scored").is_dir() and not (output / "logs/job/lost").exists()
    losses = json.loads((output / "results/model-server-losses.json").read_text())["losses"]
    assert [(loss["sandbox_id"], loss["returncode"], loss["rerun"]) for loss in losses] == [
        ("sb-1", 137, ["lost"])
    ]


def test_orchestrator_fails_when_the_server_is_lost_beyond_its_restarts(tmp_path, monkeypatch):
    status, calls, output = _orchestrate(tmp_path, monkeypatch, 0, [(None, None)])
    assert status == 1 and calls["serve"] == [1] and calls["post_run"] == 1
    failure = json.loads((output / "results/failure.json").read_text())
    assert failure["type"] == "ModelServerLost" and failure["losses"][0]["returncode"] == 137
    assert (output / "logs/job/lost").is_dir()


def test_runner_yaml_rejects_negative_server_restarts():
    from runners.modalcloud.adapter import check_runner

    runner = yaml.safe_load((JOB.parent / "runner.yaml").read_text())
    runner["model_server"]["restarts"] = -1
    with pytest.raises(ValueError, match="restarts"):
        check_runner(runner)
