import importlib.util
import json
from pathlib import Path
from urllib.error import URLError

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "unity_eval_script", Path(__file__).resolve().parents[1] / "scripts/unity_eval.py"
)
assert _SPEC is not None and _SPEC.loader is not None
unity_eval = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(unity_eval)


class _Runner:
    def fetch(self, run_id: str, output: Path) -> list[dict]:
        return [{"path": "harbor-jobs.tar.gz", "sha256": "test"}]


def test_collect_rejects_missing_trial_even_when_controller_completed(tmp_path, monkeypatch):
    def write_partial_result(experiment: Path, output: Path) -> None:
        (output / "results").mkdir()
        (output / "results/summary.json").write_text(
            json.dumps(
                {"passed": 1, "total": 1, "expected_total": 2, "errors": 0, "complete": False}
            )
        )

    monkeypatch.setattr(unity_eval, "unpack_run", lambda output: None)
    monkeypatch.setattr(unity_eval, "post_run", write_partial_result)
    hardware = tmp_path / "output/evaluation/.controller/hardware-1.json"
    hardware.parent.mkdir(parents=True)
    hardware.write_text('{"verified": true}')
    campaign = {"state": "completed", "tasks": [{"state": "completed", "job_id": "1"}]}

    with pytest.raises(ValueError, match="incomplete evaluation"):
        unity_eval.collect(_Runner(), tmp_path / "job.yaml", "trial", tmp_path / "output", campaign)

    manifest = json.loads((tmp_path / "output/results/evaluation-manifest.json").read_text())
    assert manifest["complete"] is False
    assert manifest["summary"]["expected_total"] == 2


def test_run_submits_then_collects_same_campaign(tmp_path, monkeypatch):
    calls = []

    class Runner:
        def submit(self, request):
            calls.append(("submit", request))

    runner = Runner()
    monkeypatch.setattr(unity_eval, "load_runner", lambda root, name, config: runner)
    from types import SimpleNamespace

    receipt = tmp_path / "submit-args.json"
    submission = SimpleNamespace(
        run=SimpleNamespace(connection=tmp_path / "connection.yaml"),
        request="request",
        receipt=receipt,
        record=lambda: calls.append(("record", "example")),
    )
    monkeypatch.setattr(unity_eval, "repository_root", lambda job: tmp_path)
    monkeypatch.setattr(unity_eval, "validate_experiment", lambda job, **kwargs: None)
    monkeypatch.setattr(unity_eval, "submission_for", lambda *args, **kwargs: submission)
    monkeypatch.setattr(
        unity_eval,
        "wait_for_terminal",
        lambda actual, run_id, interval: calls.append(("wait", run_id)) or {"state": "completed"},
    )
    monkeypatch.setattr(
        unity_eval,
        "collect",
        lambda actual, job, run_id, output, campaign, **kwargs: calls.append(("collect", run_id)),
    )

    assert (
        unity_eval.main(
            [
                "run",
                str(tmp_path / "job.yaml"),
                "--run-id",
                "example",
                "--runner-config",
                str(tmp_path / "connection.yaml"),
            ]
        )
        == 0
    )
    assert calls == [
        ("record", "example"),
        ("submit", "request"),
        ("wait", "example"),
        ("collect", "example"),
    ]


def test_wait_recovers_from_temporary_controller_failure(monkeypatch):
    class Runner:
        attempts = 0

        def status(self, run_id):
            self.attempts += 1
            if self.attempts == 1:
                raise URLError("temporary connection failure")
            return {"state": "completed", "tasks": [{"state": "completed"}]}

    monkeypatch.setattr(unity_eval.time, "sleep", lambda seconds: None)
    runner = Runner()
    assert unity_eval.wait_for_terminal(runner, "example", 1)["state"] == "completed"
    assert runner.attempts == 2


def test_submit_retries_uncertain_response_with_same_request(monkeypatch):
    class Runner:
        requests = []

        def submit(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                raise URLError("response lost after submit")

    class Request:
        id = "example"

    monkeypatch.setattr(unity_eval.time, "sleep", lambda seconds: None)
    runner = Runner()
    request = Request()
    unity_eval.submit_with_retries(runner, request)
    assert runner.requests == [request, request]


@pytest.mark.parametrize("entry_point", ["fetch", "collect", "unpack-fetch"])
def test_archive_download_keeps_manifest_on_refetch(tmp_path, monkeypatch, entry_point):
    from types import SimpleNamespace

    from agentic_eval import cli

    campaign = {"state": "completed", "tasks": [{"state": "completed", "job_id": "1"}]}
    job = tmp_path / "job.yaml"

    class Runner:
        def status(self, run_id):
            return campaign

        def fetch(self, run_id, output):
            archive = output / "evaluation/harbor-jobs.tar.gz"
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(b"archive fixture")
            hardware = archive.parent / ".controller/hardware-1.json"
            hardware.parent.mkdir(exist_ok=True)
            hardware.write_text('{"verified": true}')
            return [{"path": archive.name, "verified_path": str(archive)}]

        def backup(self, output):
            assert (output / "results/evaluation-manifest.json").is_file()

    entry = unity_eval if entry_point == "collect" else cli
    monkeypatch.setattr(unity_eval, "repository_root", lambda job: tmp_path)
    monkeypatch.setattr(entry, "load_runner", lambda *args: Runner())
    monkeypatch.setattr(
        entry,
        "submission_for",
        lambda *args, **kwargs: SimpleNamespace(
            run=SimpleNamespace(connection=None, path=job), receipt=tmp_path / "missing-receipt"
        ),
    )
    output = tmp_path / "out"
    command = "collect" if entry is unity_eval else "fetch"
    job_args = ["--job", str(job)] if command == "fetch" else [str(job)]
    argv = [command, *job_args, "--run-id", "fixture", "--output", str(output)]
    if entry_point == "unpack-fetch":
        monkeypatch.setattr(cli, "unpack_run", lambda output: (output / "unpacked").touch())
    else:
        argv.append("--no-unpack")
    assert entry.main(argv) == 0
    assert (output / "unpacked").is_file() == (entry_point == "unpack-fetch")
    path = output / "results/evaluation-manifest.json"
    first_bytes = path.read_bytes()
    assert entry.main(argv) == 0
    assert path.read_bytes() == first_bytes
    manifest = json.loads(first_bytes)
    assert manifest["unpacked"] is (entry_point == "unpack-fetch")
    assert manifest["complete"] is None
    assert manifest["hardware_verified"] is True
    assert manifest["artifacts"][0]["path"] == "harbor-jobs.tar.gz"
    assert (output / "evaluation/harbor-jobs.tar.gz").is_file()
    assert not (output / "logs").exists()
    assert not (output / "results/summary.json").exists()


@pytest.mark.parametrize("action", ["submit", "status", "fetch"])
def test_managed_run_stops_on_transport_failure(tmp_path, monkeypatch, action):
    from types import SimpleNamespace

    def refuse(*args):
        raise URLError("connection lost")

    runner = SimpleNamespace(
        retry_transport_errors=False, submit=refuse, status=refuse, fetch=refuse
    )
    monkeypatch.setattr(unity_eval.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    with pytest.raises(URLError):
        if action == "submit":
            unity_eval.submit_with_retries(runner, SimpleNamespace(id="run"))
        elif action == "status":
            unity_eval.wait_for_terminal(runner, "run", 1)
        else:
            unity_eval.collect(runner, tmp_path / "job.yaml", "run", tmp_path, {})
