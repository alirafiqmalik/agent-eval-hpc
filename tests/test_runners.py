import copy
import hashlib
import json
from pathlib import Path
from urllib.error import URLError

import pytest

from runners.budget import Budget
from runners.interface import ExecutionConflictError, ExecutionNotFoundError, ExecutionRequest
from runners.unityhpc.adapter import UnityRunner
from runners.unityhpc.client import Client, ControllerError

CPU_HARDWARE = {
    "id": "unity-cpu-v1",
    "gpu_count": 0,
    "allocated_cpus": 4,
    "allocated_memory_mb": 8192,
}
UNLIMITED = {"gpu_hours": None, "cpu_hours": None}


@pytest.mark.parametrize(
    "method,route,retries",
    [
        ("GET", "/status", True),
        ("POST", "/api/v1/campaigns/plan", True),
        ("POST", "/api/v1/campaigns", False),
    ],
)
def test_read_only_controller_calls_retry_disconnects(monkeypatch, method, route, retries):
    import io
    from http.client import RemoteDisconnected

    calls = []

    def urlopen(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RemoteDisconnected("connection reset during controller restart")
        return io.BytesIO(b'{"ok":true}')

    monkeypatch.setattr("runners.unityhpc.client.urlopen", urlopen)
    monkeypatch.setattr("runners.unityhpc.client.time.sleep", lambda _: None)
    client = Client("http://localhost:8301", 1, max_download_bytes=None)
    if retries:
        assert client.json(method, route) == {"ok": True}
        assert len(calls) == 2
    else:
        with pytest.raises(RemoteDisconnected):
            client.json(method, route)
        assert len(calls) == 1


def test_arm_server_pairs_with_cpu_verifier_without_duplicate_gpu_request(tmp_path):
    import yaml

    root = Path(__file__).resolve().parents[1]
    runner = UnityRunner(
        root / "src/runners/unityhpc/connections/specgym-gh200.yaml",
        Budget(tmp_path / "budget.json", **UNLIMITED),
    )
    runtime = yaml.safe_load(
        (root / "experiments/verus_specgym_reproduce/runner-single-gh200-q9.yaml").read_text()
    )
    req = ExecutionRequest(
        "gh-test",
        tmp_path,
        ("bash", "task.sh"),
        ("harbor-jobs.tar.gz",),
        runtime["hardware"],
        14400,
        environment={"EVAL_RUNNER_CONFIG": json.dumps(runtime)},
    )
    declaration = runner.declaration(req)
    evaluation, server = declaration["tasks"]
    assert declaration["max_concurrent"] == 2
    assert sum(t["resources"]["gpu_count"] for t in declaration["tasks"]) == 1
    assert evaluation["resources"]["constraint"] == "x86_64"
    assert evaluation["env"]["EVAL_MODEL_SERVER_MODE"] == "external"
    assert server["resources"]["partitions"] == ["arm-gpu"]
    assert server["resources"]["expected_gpu_name"] == "NVIDIA GH200 480GB"
    assert server["argv"][0].startswith(runner.config["server_runtime_root"])
    assert evaluation["env"]["EVAL_RUNTIME_ROOT"] == runner.config["runtime_root"]


def test_h200_submission_preserves_type_and_attestation_with_constraint_request(tmp_path):
    import yaml

    root = Path(__file__).resolve().parents[1]
    runner = UnityRunner(
        root / "src/runners/unityhpc/connections/verus-specgym.yaml",
        Budget(tmp_path / "budget.json", **UNLIMITED),
    )
    hardware = yaml.safe_load(
        (root / "experiments/verus_specgym_reproduce/runner.yaml").read_text()
    )["hardware"]
    request = ExecutionRequest("h200-probe", tmp_path, ("true",), ("result.json",), hardware, 60)
    resources = runner.declaration(request)["tasks"][0]["resources"]
    assert resources["gpu_type"] == "h200_nvl"
    assert resources["gpu_type"] in resources["constraint"].split("&")
    assert resources["gpu_request_by_constraint"] is True
    assert resources["expected_gpu_name"] == hardware["gpu_name"]
    assert resources["expected_gpu_memory_mb"] == hardware["gpu_memory_mb"]


@pytest.mark.parametrize(
    "changed", [None, "identity", "argv", "environment", "outputs", "hardware", "source", "hash"]
)
def test_unity_recovery_attests_exact_request_and_source(tmp_path, monkeypatch, changed):
    root = Path(__file__).resolve().parents[1]
    runner = UnityRunner(
        root / "src/runners/unityhpc/connections/config.yaml",
        Budget(tmp_path / "budget.json", **UNLIMITED),
    )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    request = ExecutionRequest(
        "synthetic-recovery",
        bundle,
        ("python", "task.py"),
        ("results.jsonl",),
        {"id": "synthetic-cpu", "gpu_count": 0, "allocated_cpus": 8, "allocated_memory_mb": 32768},
        600,
        environment={"EVAL_RUN_ID": "synthetic-run"},
    )
    expected = runner.declaration(request)
    expected["tasks"][0]["resources"]["constraint"] = ""
    source = "a" * 64
    monkeypatch.setattr(runner, "plan", lambda request: {"bundle": {"sha256": source}})
    observation = {
        "id": request.id,
        "request_hash": hashlib.sha256(
            json.dumps(
                {"spec": expected, "source_sha256": source}, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest(),
        "spec": {
            **copy.deepcopy(expected),
            "backend": {"synthetic": True},
            "bundle_manifest": {"sha256": source},
        },
    }
    task = observation["spec"]["tasks"][0]
    if changed == "identity":
        observation["id"] = "another-execution"
    elif changed == "argv":
        task["argv"] = ["python", "another-task.py"]
    elif changed == "environment":
        task["env"]["EVAL_RUN_ID"] = "another-run"
    elif changed == "outputs":
        task["outputs"] = ["different.jsonl"]
    elif changed == "hardware":
        task["resources"]["memory_mb"] = 65536
    elif changed == "source":
        observation["spec"]["bundle_manifest"]["sha256"] = "b" * 64
    elif changed == "hash":
        observation["request_hash"] = "c" * 64
    assert runner.attest(request, observation)["matched"] is (changed is None)


def test_unity_connection_accepts_per_user_controller_and_runtime(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("UNITYHPC_CONTROLLER_URL", "http://127.0.0.1:9999")
    monkeypatch.setenv("UNITYHPC_RUNTIME_ROOT", "/work/another-user/eval-runtime")
    runner = UnityRunner(
        root / "src/runners/unityhpc/connections/short.yaml",
        Budget(tmp_path / "budget.json", **UNLIMITED),
    )
    request = ExecutionRequest(
        "other-user", tmp_path, ("true",), ("result.json",), CPU_HARDWARE, 60
    )
    assert runner.client.url == "http://127.0.0.1:9999"
    assert runner.declaration(request)["tasks"][0]["env"]["EVAL_RUNTIME_ROOT"] == (
        "/work/another-user/eval-runtime"
    )


def test_external_connection_keeps_budget_in_project(tmp_path):
    import yaml

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "src/runners/unityhpc/connections/short.yaml").read_text())
    external = tmp_path / "personal-connection.yaml"
    external.write_text(yaml.safe_dump(config))
    runner = UnityRunner(external)
    assert runner.budget.path == root / ".cache/budget.json"


def test_retries_reserve_the_full_budget_and_duplicates_do_not_double_charge(tmp_path):
    budget = Budget(tmp_path / "budget.json", gpu_hours=1, cpu_hours=None)
    budget.reserve("same", 1, 1800, 2)
    budget.reserve("same", 1, 1800, 2)
    with pytest.raises(ValueError, match="exhausted"):
        budget.reserve("another", 1, 1)
    assert json.loads((tmp_path / "budget.json").read_text())["same"]["gpu_seconds"] == 3600


def test_settled_usage_preserves_hold_and_never_double_refunds(tmp_path):
    budget = Budget(tmp_path / "budget.json", gpu_hours=1 / 6, cpu_hours=None)
    budget.reserve("finished", 1, 600)
    proof = {"job_id": "1", "state": "FAILED"}
    budget.settle("finished", 1, 61, proof)
    budget.settle("finished", 1, 61, proof)
    budget.reserve("finished", 1, 600)
    budget.reserve("next", 1, 480)
    ledger = json.loads(budget.path.read_text())
    assert ledger["finished"]["gpu_seconds"] == 120
    assert ledger["finished"]["reservation"]["gpu_seconds"] == 600
    assert sum(row["gpu_seconds"] for row in ledger.values()) == 600
    with pytest.raises(ValueError, match="exhausted"):
        budget.reserve("overspend", 1, 1)
    with pytest.raises(ValueError, match="evidence changed"):
        budget.settle("finished", 1, 60, proof)


@pytest.mark.parametrize("unlimited", [False, True])
def test_scheduler_overrun_is_accounted_and_finite_future_caps_still_apply(tmp_path, unlimited):
    path = tmp_path / "budget.json"
    budget = Budget(path, gpu_hours=None, cpu_hours=None if unlimited else 1 / 60)
    budget.reserve("cpu-finished", 0, 60)
    proof = {"job_id": "synthetic-terminal", "state": "TIMEOUT"}
    budget.settle("cpu-finished", 0, 87, proof)
    budget.settle("cpu-finished", 0, 87, proof)
    record = json.loads(path.read_text())["cpu-finished"]
    assert record["cpu_seconds"] == 120
    assert record["reservation"]["cpu_seconds"] == 60
    assert record["reservation_overrun"]["cpu_seconds"] == 60
    if unlimited:
        budget.reserve("next", 0, 60)
    else:
        with pytest.raises(ValueError, match="budget exhausted"):
            budget.reserve("next", 0, 60)
    with pytest.raises(ValueError, match="evidence changed"):
        budget.settle("cpu-finished", 0, 88, proof)


@pytest.mark.parametrize("invalid", [None, "active", "queue", "retry", "hardware", "duration"])
def test_only_proven_terminal_allocation_releases_hold(tmp_path, invalid):
    budget = Budget(tmp_path / "budget.json", **UNLIMITED)
    budget.reserve("campaign", 1, 600)
    root = Path(__file__).resolve().parents[1]
    runner = UnityRunner(root / "src/runners/unityhpc/connections/config.yaml", budget)
    resources = {"gpu_count": 1}
    attestation = {"verified": True, "job_id": "42", "requested": resources, "gpus": [{}]}
    if invalid == "hardware":
        attestation["verified"] = False
    hardware_file = tmp_path / "hardware.json"
    hardware_file.write_text(json.dumps(attestation))
    status = {
        "id": "campaign",
        "state": "failed",
        "spec": {"max_attempts": 1},
        "tasks": [
            {
                "attempt": 1,
                "job_id": "42",
                "spec": {"resources": resources},
                "observation": {
                    "job_id": "42",
                    "source": "ACCOUNTING",
                    "state": "FAILED",
                    "elapsed_seconds": 61,
                    "start": "2026-10-06T00:00:00",
                    "end": "2026-10-06T00:01:01",
                },
            }
        ],
    }
    if invalid == "active":
        status["state"] = "running"
    elif invalid == "queue":
        status["tasks"][0]["observation"]["source"] = "QUEUE"
    elif invalid == "retry":
        status["spec"]["max_attempts"] = 2
    elif invalid == "duration":
        status["tasks"][0]["observation"]["end"] = "Unknown"
    runner._settle_terminal(
        status,
        [
            {
                "path": ".controller/hardware-1.json",
                "sha256": "a" * 64,
                "verified_path": str(hardware_file),
            }
        ],
    )
    charged = json.loads(budget.path.read_text())["campaign"]["gpu_seconds"]
    assert charged == (120 if invalid is None else 600)


def test_uncertain_submission_keeps_reservation(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    budget = Budget(tmp_path / "budget.json", **UNLIMITED)
    runner = UnityRunner(root / "src/runners/unityhpc/connections/config.yaml", budget)
    monkeypatch.setattr(runner.client, "json", lambda *a: (_ for _ in ()).throw(TimeoutError()))
    request = ExecutionRequest(
        "uncertain", tmp_path, ("python", "worker.py"), ("result.json",), CPU_HARDWARE, 300
    )
    with pytest.raises(TimeoutError):
        runner.submit(request)
    assert "uncertain" in json.loads(budget.path.read_text())


def test_definite_rejection_releases_unsubmitted_budget(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    budget = Budget(tmp_path / "budget.json", **UNLIMITED)
    runner = UnityRunner(root / "src/runners/unityhpc/connections/config.yaml", budget)
    monkeypatch.setattr(
        runner.client, "json", lambda *a: (_ for _ in ()).throw(ControllerError(400, "invalid"))
    )
    request = ExecutionRequest(
        "rejected", tmp_path, ("python", "worker.py"), ("result.json",), CPU_HARDWARE, 300
    )
    with pytest.raises(ControllerError):
        runner.submit(request)
    assert json.loads(budget.path.read_text()) == {}


@pytest.mark.parametrize("path", ["../escape", "/absolute", "."])
def test_artifact_paths_are_confined_before_network_access(tmp_path, path):
    receipt = {"path": path, "download_url": "/artifact", "size_bytes": 1, "sha256": "a" * 64}
    with pytest.raises(ValueError, match="path"):
        Client("http://127.0.0.1:1", 30, max_download_bytes=None).download(receipt, tmp_path)


def test_artifact_receipt_cannot_redirect_to_another_host(tmp_path):
    receipt = {
        "path": "result.json",
        "download_url": "http://another-host/result",
        "size_bytes": 1,
        "sha256": "a" * 64,
    }
    with pytest.raises(ValueError, match="origin"):
        Client("http://127.0.0.1:1", 30, max_download_bytes=None).download(receipt, tmp_path)


@pytest.mark.parametrize("limit,expected", [(None, None), (2, 2 * 1024**3)])
def test_runner_honors_configured_artifact_download_limit(tmp_path, limit, expected):
    import yaml

    config = yaml.safe_load(
        (
            Path(__file__).resolve().parents[1] / "src/runners/unityhpc/connections/config.yaml"
        ).read_text()
    )
    config["download_limit_gib"] = limit
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    backend = UnityRunner(path, Budget(tmp_path / "budget.json", **UNLIMITED))
    assert backend.client.max_download_bytes == expected


@pytest.mark.parametrize("unlimited", [False, True])
def test_large_artifact_respects_limit_and_still_requires_exact_stream(
    tmp_path, monkeypatch, unlimited
):
    import io
    from types import SimpleNamespace

    from runners.unityhpc import client

    calls = []

    def response(*args, **kwargs):
        calls.append(args)
        value = io.BytesIO(b"truncated artifact")
        value.url = "http://127.0.0.1:1/artifact"
        return value

    monkeypatch.setattr(client, "urlopen", response)
    monkeypatch.setattr(client.shutil, "disk_usage", lambda path: SimpleNamespace(free=8 * 1024**3))
    receipt = {
        "path": "evidence.tar.gz",
        "download_url": "/artifact",
        "size_bytes": 2 * 1024**3,
        "sha256": "a" * 64,
    }
    with pytest.raises(
        ValueError, match="digest or size mismatch" if unlimited else "download limit"
    ):
        Client(
            "http://127.0.0.1:1", 30, max_download_bytes=None if unlimited else 1024**3
        ).download(receipt, tmp_path)
    assert bool(calls) is unlimited
    assert not (tmp_path / "evidence.tar.gz").exists()
    assert not list(tmp_path.glob(".download-*"))


@pytest.mark.parametrize("qos", [None, "short"])
def test_controller_schema_copies_the_allocation(tmp_path, qos):
    root = Path(__file__).resolve().parents[1]
    runner = UnityRunner(
        root / "src/runners/unityhpc/connections/config.yaml",
        Budget(tmp_path / "budget.json", **UNLIMITED),
    )
    if qos:
        runner.config["qos"] = qos
    hardware = {
        "id": "unity-a100-v1",
        "gpu_count": 1,
        "gpu_name": "NVIDIA A100-SXM4-80GB",
        "gpu_memory_mb": 81920,
        "allocated_cpus": 8,
        "allocated_memory_mb": 65536,
    }
    request = ExecutionRequest(
        "comparison",
        tmp_path,
        ("bash", "worker.sh"),
        ("results.jsonl",),
        hardware,
        3600,
    )
    declaration = runner.declaration(request)
    assert "AGENTS.md" in declaration["bundle"]["exclude"]
    assert "CLAUDE.md" in declaration["bundle"]["exclude"]
    assert "artifacts" in declaration["bundle"]["exclude"]
    task = declaration["tasks"][0]
    assert task["model_class"] == hardware["id"]
    assert task["resources"]["expected_gpu_memory_mb"] == 81920
    assert task["resources"]["gpu_memory_tolerance_mb"] == 0
    assert task["resources"]["cpus"] == 8
    assert task["resources"]["memory_mb"] == 65536
    assert task["resources"].get("qos") == qos


def test_core_does_not_import_controller_or_scheduler_knowledge():
    root = Path(__file__).resolve().parents[1]
    sources = list((root / "src/agentic_eval").rglob("*.py"))
    for path in sources:
        source = path.read_text()
        assert "HPC_" not in source, path
        assert "SLURM_" not in source, path
        assert "runners.unityhpc" not in source, path
        assert "/api/v1/campaigns" not in source, path


def test_moved_connection_keeps_the_project_budget_ledger():
    root = Path(__file__).resolve().parents[1]
    runner = UnityRunner(root / "src/runners/unityhpc/connections/config.yaml")
    assert runner.budget.path == root / ".cache/budget.json"


def test_model_metadata_staging_keeps_weights_and_optional_lookups_local(tmp_path):
    from runners.unityhpc.jobs.model_metadata import stage_metadata

    source = tmp_path / "shared"
    source.mkdir()
    (source / "config.json").write_text('{"model_type": "qwen3_5"}')
    (source / "model.safetensors.index.json").write_text("{}")
    (source / "weights.safetensors").write_bytes(b"unchanged pinned weights")
    (source / ".cache").mkdir()
    (source / ".cache/lock").write_text("download metadata")
    destination = tmp_path / "local"
    receipt = stage_metadata(source, destination)
    assert (destination / "weights.safetensors").is_symlink()
    assert (destination / "weights.safetensors").resolve() == source / "weights.safetensors"
    assert (destination / "config.json").read_bytes() == (source / "config.json").read_bytes()
    assert not (destination / "config.json").is_symlink()
    assert not (destination / "model.safetensors.index.json").is_symlink()
    assert not (destination / ".cache").exists()
    assert not (destination / "processor_config.json").exists()
    assert len(receipt["files"]) == 3
    # Removing the temporary metadata must never remove the original checkpoint.
    import shutil

    shutil.rmtree(destination)
    assert (source / "weights.safetensors").read_bytes() == b"unchanged pinned weights"


def test_tracked_connection_profiles_hold_no_per_user_settings():
    import yaml

    from runners.unityhpc.connection import CONNECTIONS, LOCAL_KEYS

    for profile in CONNECTIONS.glob("*.yaml"):
        if profile.name.startswith("local"):
            continue
        assert not LOCAL_KEYS & set(yaml.safe_load(profile.read_text())), profile.name


def test_connection_without_local_settings_names_the_template(tmp_path, monkeypatch):
    from runners.unityhpc.connection import CONNECTIONS, load_connection

    monkeypatch.setenv("UNITYHPC_LOCAL_CONFIG", str(tmp_path / "absent.yaml"))
    with pytest.raises(ValueError, match="local.example.yaml"):
        load_connection(CONNECTIONS / "config.yaml")


def test_local_settings_cannot_override_hardware(tmp_path, monkeypatch):
    from runners.unityhpc.connection import CONNECTIONS, load_connection

    local = tmp_path / "local.yaml"
    local.write_text("controller_url: http://127.0.0.1:1\nruntime_root: /work/x\ngpu_type: h100\n")
    monkeypatch.setenv("UNITYHPC_LOCAL_CONFIG", str(local))
    with pytest.raises(ValueError, match="gpu_type"):
        load_connection(CONNECTIONS / "config.yaml")


def test_repository_gpu_profiles_match_their_allocations(tmp_path, monkeypatch):
    import yaml

    root = Path(__file__).resolve().parents[1]
    connections = root / "src/runners/unityhpc/connections"
    starter = root / "experiments/unityhpc-starter-experiment"
    specgym = root / "experiments/verus_specgym_reproduce"
    telecom = root / "experiments/Telecom-QA-basicRAG"
    pairs = {
        (telecom / "runner.yaml", "telecom-qa-l40s.yaml"),
        (telecom / "runner-a100.yaml", "telecom-qa-a100.yaml"),
        (starter / "runner.yaml", "config.yaml"),
        (starter / "runner.yaml", "short.yaml"),
        (specgym / "runner-early-h100.yaml", "specgym-h100.yaml"),
    }
    for matrix in ("acceleration.yaml", "checkpointed.yaml", "single-gpu.yaml"):
        raw = (specgym / matrix).read_text()
        profiles = yaml.safe_load(
            raw.replace("{runtime_root}/models-fast", '"{runtime_root}/models-fast"')
        )["profiles"]
        pairs.update((specgym / p["runner"], p["connection"]) for p in profiles.values())
        pairs.update(
            (specgym / p["runner"], p["fast_connection"])
            for p in profiles.values()
            if "fast_connection" in p
        )
    local = tmp_path / "local.yaml"
    local.write_text(
        "controller_url: http://127.0.0.1:1\nruntime_root: /work/runtime\n"
        "server_runtime_root: /work/arm\ndata_root: /work/data\n"
    )
    monkeypatch.setenv("UNITYHPC_LOCAL_CONFIG", str(local))
    assert {profile for _, profile in pairs} == {
        p.name for p in connections.glob("*.yaml") if not p.name.startswith("local.")
    }
    for runner_config, profile in sorted(pairs):
        hardware = yaml.safe_load(runner_config.read_text())["hardware"]
        request = ExecutionRequest("probe", tmp_path, ("true",), ("out",), hardware, 60)
        runner = UnityRunner(connections / profile)
        declaration = runner.declaration(request)
        assert declaration["tasks"][0]["env"]["EVAL_DATA_ROOT"] == "/work/data"
        assert set(declaration["bundle"]["exclude"]) >= {
            "experiments/private/*/raw",
            "experiments/private/*/offline",
            "experiments/private/*/notes",
        }
    hardware = yaml.safe_load((starter / "runner.yaml").read_text())["hardware"]
    runner = UnityRunner(connections / "config.yaml")
    request = ExecutionRequest(
        "probe", tmp_path, ("true",), ("out",), {**hardware, "gpu_name": "A1000"}, 60
    )
    with pytest.raises(ValueError, match="does not match"):
        runner.declaration(request)


MANAGED = {
    "project_id": "example-project",
    "storage_bytes": 2 * 1024**3,
    "result_bytes": 1024**3,
    "assets": ["EXAMPLE_IMAGE", "EXAMPLE_DATA"],
    "asset_sha256": {"EXAMPLE_IMAGE": "a" * 64, "EXAMPLE_DATA": "b" * 64},
}
PLAIN_TASK_KEYS = {"task_id", "model_class", "argv", "env", "resources", "outputs", "depends_on"}


def _managed_runner(tmp_path, base="config.yaml", **settings):
    import yaml

    connections = Path(__file__).resolve().parents[1] / "src/runners/unityhpc/connections"
    profile = yaml.safe_load((connections / base).read_text())
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump({**profile, **settings}))
    return UnityRunner(path, Budget(tmp_path / "budget.json", **UNLIMITED))


def _cpu_request(tmp_path):
    return ExecutionRequest(
        "managed-probe", tmp_path, ("python", "task.py"), ("results.jsonl",), CPU_HARDWARE, 600
    )


def test_profile_without_managed_keys_keeps_the_declaration(tmp_path):
    root = Path(__file__).resolve().parents[1]
    runner = UnityRunner(
        root / "src/runners/unityhpc/connections/config.yaml",
        Budget(tmp_path / "budget.json", **UNLIMITED),
    )
    declaration = runner.declaration(_cpu_request(tmp_path))
    assert set(declaration) == {
        "schema_version",
        "campaign_id",
        "bundle",
        "max_concurrent",
        "max_attempts",
        "tasks",
    }
    assert set(declaration["tasks"][0]) == PLAIN_TASK_KEYS
    assert _managed_runner(tmp_path).declaration(_cpu_request(tmp_path)) == declaration


def test_managed_profile_keys_enter_the_declaration(tmp_path):
    checkpoints = ["state/checkpoint.json"]
    task = {"container": "EXAMPLE_IMAGE", "checkpoints": checkpoints}
    runner = _managed_runner(tmp_path, **MANAGED, tasks={"evaluation": task})
    declaration = runner.declaration(_cpu_request(tmp_path))
    assert {key: declaration[key] for key in MANAGED} == MANAGED
    (evaluation,) = declaration["tasks"]
    assert set(evaluation) == PLAIN_TASK_KEYS | {"container", "checkpoints"}
    assert (evaluation["container"], evaluation["checkpoints"]) == ("EXAMPLE_IMAGE", checkpoints)
    # Each declaration owns its values, so a change to one does not reach the next.
    declaration["assets"].append("OTHER")
    evaluation["checkpoints"].append("other")
    again = runner.declaration(_cpu_request(tmp_path))
    assert again["assets"] == MANAGED["assets"]
    assert again["tasks"][0]["checkpoints"] == checkpoints


def test_task_settings_reach_only_their_task(tmp_path):
    import yaml

    root = Path(__file__).resolve().parents[1]
    runner = _managed_runner(
        tmp_path,
        "specgym-gh200.yaml",
        assets=["SERVER_IMAGE"],
        asset_sha256={"SERVER_IMAGE": "a" * 64},
        tasks={"model-server": {"container": "SERVER_IMAGE"}},
    )
    runtime = yaml.safe_load(
        (root / "experiments/verus_specgym_reproduce/runner-single-gh200-q9.yaml").read_text()
    )
    request = ExecutionRequest(
        "gh-managed",
        tmp_path,
        ("bash", "task.sh"),
        ("harbor-jobs.tar.gz",),
        runtime["hardware"],
        14400,
        environment={"EVAL_RUNNER_CONFIG": json.dumps(runtime)},
    )
    evaluation, server = runner.declaration(request)["tasks"]
    assert server["container"] == "SERVER_IMAGE"
    assert "container" not in evaluation
    # A run without the server task ignores the server settings.
    (single,) = runner.declaration(_cpu_request(tmp_path))["tasks"]
    assert "container" not in single


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"project_id": ""}, "project_id"),
        ({"project_id": 7}, "project_id"),
        ({"storage_bytes": 0}, "storage_bytes"),
        ({"storage_bytes": True}, "storage_bytes"),
        ({"result_bytes": "1024"}, "result_bytes"),
        ({"assets": "EXAMPLE_IMAGE"}, "assets"),
        ({"assets": ["EXAMPLE_IMAGE"]}, "asset_sha256"),
        ({"tasks": {"evaluation": {"container": "UNKNOWN"}}}, "container"),
        ({"tasks": {"evaluation": {"checkpoints": ["."]}}}, "checkpoints"),
        ({"assets": ["EXAMPLE_IMAGE", "EXAMPLE_IMAGE"]}, "assets"),
        ({"assets": ["EXAMPLE_IMAGE"], "asset_sha256": {}}, "asset_sha256"),
        (
            {"assets": ["EXAMPLE_IMAGE"], "asset_sha256": {"EXAMPLE_IMAGE": "A" * 64}},
            "asset_sha256",
        ),
        ({"asset_sha256": {"EXAMPLE_IMAGE": "a" * 64}}, "asset_sha256"),
        ({"tasks": None}, "tasks may set only"),
        ({"tasks": {"other": {}}}, "tasks may set only"),
        ({"tasks": {"evaluation": {"image": "EXAMPLE_IMAGE"}}}, "tasks may set only"),
        ({"tasks": {"evaluation": {"container": ""}}}, "container"),
        ({"tasks": {"evaluation": {"checkpoints": "state.json"}}}, "checkpoints"),
        ({"tasks": {"evaluation": {"checkpoints": ["./state.json"]}}}, "checkpoints"),
        ({"tasks": {"evaluation": {"checkpoints": ["../state.json"]}}}, "checkpoints"),
        ({"tasks": {"evaluation": {"checkpoints": ["/state.json"]}}}, "checkpoints"),
    ],
)
def test_malformed_managed_keys_stop_before_the_controller(
    tmp_path, monkeypatch, settings, message
):
    monkeypatch.setattr(Client, "json", lambda *a: pytest.fail("controller was called"))
    with pytest.raises(ValueError, match=message):
        _managed_runner(tmp_path, **settings)


@pytest.mark.parametrize(
    "error,raised",
    [
        (ControllerError(409, "conflict"), ExecutionConflictError),
        (ControllerError(503, "unavailable"), ControllerError),
        (URLError("refused"), URLError),
    ],
)
def test_managed_submission_stops_on_conflict_unavailable_or_no_connection(
    tmp_path, monkeypatch, error, raised
):
    runner = _managed_runner(tmp_path, **MANAGED)
    calls = []

    def refuse(*args):
        calls.append(args[:2])
        if args[1].endswith("/plan"):
            return {"assets": _planned_assets()}
        raise error

    monkeypatch.setattr(runner.client, "json", refuse)
    with pytest.raises(raised):
        runner.submit(_cpu_request(tmp_path))
    assert calls == [("POST", "/api/v1/campaigns/plan"), ("POST", "/api/v1/campaigns")]
    assert "managed-probe" in json.loads(runner.budget.path.read_text())


def _planned_assets():
    return [{"name": name, "sha256": pin} for name, pin in MANAGED["asset_sha256"].items()]


@pytest.mark.parametrize("case", ["absent", "missing", "changed", "duplicate", "malformed", "ok"])
def test_managed_submit_checks_plan_before_reserving_or_creating(tmp_path, monkeypatch, case):
    runner = _managed_runner(tmp_path, **MANAGED)
    planned = _planned_assets()[::-1]
    if case == "missing":
        planned.pop()
    if case == "changed":
        planned[0]["sha256"] = "f" * 64
    if case == "duplicate":
        planned.append(planned[0])
    if case == "malformed":
        planned[0] = None
    routes = []

    def respond(method, route, body):
        routes.append(route)
        if route.endswith("/plan"):
            return {} if case == "absent" else {"assets": planned}
        return {"campaign": {"id": body["campaign_id"]}}

    monkeypatch.setattr(runner.client, "json", respond)
    if case == "ok":
        assert runner.submit(_cpu_request(tmp_path)) == {"id": "managed-probe"}
        assert routes == ["/api/v1/campaigns/plan", "/api/v1/campaigns"]
    else:
        with pytest.raises(ValueError, match="asset"):
            runner.submit(_cpu_request(tmp_path))
        assert routes == ["/api/v1/campaigns/plan"]
        assert not runner.budget.path.exists()


@pytest.mark.parametrize("action", ["plan", "status", "submit"])
@pytest.mark.parametrize("failure", ["unavailable", "disconnect"])
def test_managed_calls_stop_at_the_first_transport_error(tmp_path, monkeypatch, action, failure):
    import io
    from urllib.error import HTTPError

    calls = []
    runner = _managed_runner(tmp_path, **MANAGED)

    def unavailable(request, **kwargs):
        calls.append(request.selector)
        if action == "submit" and request.selector.endswith("/plan"):
            return io.BytesIO(json.dumps({"assets": _planned_assets()}).encode())
        if failure == "disconnect":
            raise URLError("lost connection")
        body = io.BytesIO(b'{"ok":false,"error":"scratch unavailable","status":503}')
        raise HTTPError(request.full_url, 503, "unavailable", {}, body)

    monkeypatch.setattr("runners.unityhpc.client.urlopen", unavailable)
    monkeypatch.setattr("runners.unityhpc.client.time.sleep", lambda _: pytest.fail("retry"))
    with pytest.raises(URLError if failure == "disconnect" else ControllerError):
        getattr(runner, action)("managed-probe" if action == "status" else _cpu_request(tmp_path))
    if action == "submit":
        assert calls == ["/api/v1/campaigns/plan", "/api/v1/campaigns"]
        holds = json.loads(runner.budget.path.read_text())
        assert ("managed-probe" in holds) == (failure == "disconnect")
    else:
        assert len(calls) == 1


def test_managed_plan_conflict_preserves_existing_reservation(tmp_path, monkeypatch):
    runner = _managed_runner(tmp_path, **MANAGED)
    request = _cpu_request(tmp_path)
    runner.budget.reserve(request.id, 0, request.walltime_seconds)
    before = runner.budget.path.read_bytes()

    def conflict(method, route, body):
        assert route.endswith("/plan")
        raise ControllerError(409, "catalog entry changed")

    monkeypatch.setattr(runner.client, "json", conflict)
    with pytest.raises(ExecutionConflictError):
        runner.submit(request)
    assert runner.budget.path.read_bytes() == before


@pytest.mark.parametrize("choice", ["auto", "local", "gdrive"])
def test_explicit_result_storage_reaches_plan_submit_and_attestation(tmp_path, monkeypatch, choice):
    storage = {key: MANAGED[key] for key in ("project_id", "storage_bytes", "result_bytes")}
    runner = _managed_runner(tmp_path, **storage, result_storage=choice)
    request = _cpu_request(tmp_path)
    sent = []

    def controller(method, route, body=None):
        sent.append((route, body))
        if route.endswith("/plan"):
            return {"bundle": {"sha256": "a" * 64}, "result_storage": choice}
        return {"campaign": {"id": request.id}}

    monkeypatch.setattr(runner.client, "json", controller)
    runner.plan(request)
    runner.submit(request)
    assert [body["result_storage"] for _, body in sent] == [choice, choice]
    # The controller stores the declared preference in the spec it attests.
    spec = copy.deepcopy(sent[-1][1])
    spec["tasks"][0]["resources"].setdefault("constraint", "")
    observation = {
        "id": request.id,
        "spec": {**spec, "backend": {}, "bundle_manifest": {"sha256": "a" * 64}},
        "request_hash": hashlib.sha256(
            json.dumps(
                {"spec": spec, "source_sha256": "a" * 64}, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest(),
    }
    assert runner.attest(request, observation)["matched"] is True
    observation["spec"].pop("result_storage")
    assert runner.attest(request, observation)["matched"] is False


def test_omitted_result_storage_keeps_the_earlier_request_identity(tmp_path):
    storage = {key: MANAGED[key] for key in ("project_id", "storage_bytes", "result_bytes")}
    declaration = _managed_runner(tmp_path, **storage).declaration(_cpu_request(tmp_path))
    assert "result_storage" not in declaration


@pytest.mark.parametrize("value", ["drive", "", None, 1, "LOCAL"])
def test_unknown_result_storage_stops_before_the_controller(tmp_path, monkeypatch, value):
    monkeypatch.setattr(Client, "json", lambda *a: pytest.fail("controller was called"))
    with pytest.raises(ValueError, match="result_storage"):
        _managed_runner(tmp_path, project_id="example-project", result_storage=value)


def _results_controller(pages, payload, served):
    """Loopback controller: paged project listing and one scoped artifact route."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            served.append((url.path, query))
            if url.path == "/api/v1/results":
                body = json.dumps(pages[query.get("after", "")]).encode()
            elif url.path.endswith("/artifacts"):
                body = payload
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _project_runner(tmp_path, monkeypatch, url):
    monkeypatch.setenv("UNITYHPC_CONTROLLER_URL", url)
    return _managed_runner(
        tmp_path,
        project_id="example-project",
        storage_bytes=1024,
        result_bytes=1024,
        result_storage="local",
    )


@pytest.mark.parametrize("tampered", [False, True])
def test_project_reader_pages_results_and_verifies_one_selected_file(
    tmp_path, monkeypatch, tampered
):
    payload = b'{"answer": 42}\n'
    receipt = {
        "path": "metrics.json",
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    row = {
        "project_id": "example-project",
        "task_id": "evaluation",
        "attempt": 1,
        "destination": "local",
        "state": "local_verified",
    }
    pages = {
        "": {
            "results": [{**row, "campaign_id": "older", "files": [receipt]}],
            "next_cursor": 7,
        },
        "7": {
            "results": [{**row, "campaign_id": "run-1", "files": [receipt]}],
            "next_cursor": None,
        },
    }
    served = []
    server = _results_controller(pages, payload + (b"x" if tampered else b""), served)
    try:
        runner = _project_runner(tmp_path, monkeypatch, f"http://127.0.0.1:{server.server_port}")
        assert [r["campaign_id"] for r in runner.results()] == ["older", "run-1"]
        destination = tmp_path / "read"
        if tampered:
            with pytest.raises(ValueError, match="size"):
                runner.read("run-1", "evaluation", 1, "metrics.json", destination)
            assert not (destination / "metrics.json").exists()
            return
        verified = runner.read("run-1", "evaluation", 1, "metrics.json", destination)
    finally:
        server.shutdown()
    assert json.loads(Path(verified["verified_path"]).read_text()) == {"answer": 42}
    assert verified["sha256"] == receipt["sha256"]
    # Only the selected file was read, through the project-scoped artifact route.
    route, query = served[-1]
    assert route == "/api/v1/campaigns/run-1/artifacts"
    assert query == {
        "project_id": "example-project",
        "task_id": "evaluation",
        "attempt": "1",
        "path": "metrics.json",
    }
    assert [q.get("after") for r, q in served if r == "/api/v1/results"] == [None, "7"] * 2
    assert sorted(p.name for p in destination.iterdir()) == ["metrics.json"]


def test_project_reader_refuses_unpublished_or_other_attempts(tmp_path, monkeypatch):
    pages = {
        "": {
            "results": [
                {
                    "project_id": "example-project",
                    "campaign_id": "run-1",
                    "task_id": "evaluation",
                    "attempt": 1,
                    "state": "pending",
                    "files": [],
                }
            ],
            "next_cursor": None,
        }
    }
    served = []
    server = _results_controller(pages, b"", served)
    try:
        runner = _project_runner(tmp_path, monkeypatch, f"http://127.0.0.1:{server.server_port}")
        for attempt in (1, 2):
            with pytest.raises(ExecutionNotFoundError):
                runner.read("run-1", "evaluation", attempt, "metrics.json", tmp_path / "out")
    finally:
        server.shutdown()
    assert all(route == "/api/v1/results" for route, _ in served)


def test_project_reader_needs_a_project_id(tmp_path):
    runner = _managed_runner(tmp_path)
    with pytest.raises(ValueError, match="project_id"):
        runner.results()


def test_cli_lists_and_reads_through_the_project_reader(monkeypatch, capsys):
    from agentic_eval import cli

    calls = []

    class Reader:
        def results(self):
            return [{"campaign_id": "run-1"}]

        def read(self, *args):
            calls.append(args)
            return {"path": args[3], "sha256": "a" * 64}

    monkeypatch.setattr(cli, "load_runner", lambda root, name, config: Reader())
    assert cli.main(["results"]) == 0
    read = ["read", "--run-id", "run-1", "--task-id", "evaluation", "--attempt", "2"]
    assert cli.main([*read, "--path", "metrics.json", "--output", "out"]) == 0
    assert calls == [("run-1", "evaluation", 2, "metrics.json", Path("out"))]
    lines = capsys.readouterr().out.splitlines()
    assert json.loads(lines[0]) == {"campaign_id": "run-1"}
    assert json.loads(lines[1])["path"] == "metrics.json"
    assert cli.main([*read, "--runner", "modal", "--path", "m.json", "--output", "o"]) == 2
