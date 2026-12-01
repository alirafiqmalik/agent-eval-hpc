"""Serve the experiment model in a Modal GPU sandbox, then run Harbor once.

Runs inside the orchestrator Function (see runners/modalcloud/app.py), which
sets EVAL_OUTPUT_DIR, EVAL_RUN_ID, and EVAL_MODAL_APP. The model server is a
separate sandbox with an HTTPS tunnel and a per-run API key, so trial sandboxes
reach it like any OpenAI endpoint.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import modal
import yaml

from agentic_eval.launch import post_run
from runners.modalcloud.environment import RUN_TAG

MODEL_CACHE = "/root/.cache/huggingface"
# Seconds between model server liveness checks while Harbor runs.
SERVER_POLL_SECONDS = 10


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _request(url: str, key: str, body: dict | None = None, timeout: int = 30) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def gpu_attestation(rows: list[str], server: dict) -> dict:
    """Compare nvidia-smi rows ("name, memory MiB") with the requested GPU."""
    gpus = []
    for row in rows:
        name, _, memory = row.rpartition(",")
        gpus.append({"name": name.strip(), "memory_mb": int(memory.strip())})
    tolerance = server.get("gpu_memory_tolerance_mb", 0)
    verified = len(gpus) == server["gpu_count"] and all(
        gpu["name"] in server["gpu_names"]
        and abs(gpu["memory_mb"] - server["gpu_memory_mb"]) <= tolerance
        for gpu in gpus
    )
    requested = {
        key: server.get(key)
        for key in ("gpu", "gpu_count", "gpu_names", "gpu_memory_mb", "gpu_memory_tolerance_mb")
    }
    return {"verified": verified, "requested": requested, "gpus": gpus}


def served_name(server: dict, model: str) -> str:
    return server.get("served_model_name") or model.rsplit("/", 1)[-1]


def server_command(server: dict, model: str) -> str:
    """Fill the three placeholders. Other braces stay, for JSON flag values."""
    values = {"model": model, "port": server["port"], "context_length": server["context_length"]}
    command = server["command"]
    for name, value in values.items():
        command = command.replace("{" + name + "}", str(value))
    return command


def start_server(app, server: dict, model: str, tags: dict, walltime: int):
    key = secrets.token_urlsafe(32)
    command = server_command(server, model)
    cache = modal.Volume.from_name(os.environ["EVAL_MODAL_MODEL_CACHE"], create_if_missing=True)
    sandbox = modal.Sandbox.create(
        "sh",
        "-c",
        "exec " + command,
        app=app,
        # Server images such as vllm-openai set ENTRYPOINT; run the configured command alone.
        image=modal.Image.from_registry(server["image"]).entrypoint([]),
        gpu=f"{server['gpu']}:{server['gpu_count']}",
        cpu=server["cpus"],
        memory=server["memory_mb"],
        timeout=walltime,
        encrypted_ports=[server["port"]],
        secrets=[modal.Secret.from_dict({"VLLM_API_KEY": key})],
        volumes={MODEL_CACHE: cache},
        tags=tags,
    )
    url = sandbox.tunnels(timeout=server.get("startup_timeout_seconds", 900))[server["port"]].url
    return sandbox, url.rstrip("/"), key


def wait_ready(sandbox, url: str, key: str, name: str, timeout: int) -> dict:
    """Return /v1/models once vLLM lists the served model; fail if the server exits."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sandbox.poll() is not None:
            raise RuntimeError(f"model server exited with code {sandbox.returncode}")
        try:
            models = _request(f"{url}/v1/models", key, timeout=15)
            if any(entry.get("id") == name for entry in models.get("data", [])):
                return models
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            pass
        time.sleep(10)
    raise RuntimeError(f"model server did not list {name} within {timeout} seconds")


def supervise(command: list[str], env: dict, sandbox, poll: float = SERVER_POLL_SECONDS):
    """Run Harbor until it exits. Stop it when the model server exits first.

    Returns (exit code, None) or (None, the last time the server answered a poll).
    A Modal GPU sandbox can be preempted; without this check Harbor scores every
    remaining trial against a dead endpoint as an agent error.
    """
    process = subprocess.Popen(command, env=env, start_new_session=True)
    alive_at = time.time()
    while True:
        try:
            return process.wait(timeout=poll), None
        except subprocess.TimeoutExpired:
            pass
        try:
            exited = sandbox is not None and sandbox.poll() is not None
        except (modal.exception.Error, OSError) as error:
            # A failed status call says nothing about the server; ask again next poll.
            print(f"model server poll failed: {error}", file=sys.stderr)
            continue
        if not exited:
            alive_at = time.time()
            continue
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return None, alive_at


def discard_failed_since(logs: Path, since: float) -> list[str]:
    """Remove trials that failed after the server was last seen alive.

    Harbor resumes the job and runs these trials again. Trials that finished
    with a result before that time stay as they are.
    """
    removed = []
    for result in sorted(logs.glob("*/*/result.json")):
        try:
            record = json.loads(result.read_text())
            finished = datetime.fromisoformat(record["finished_at"]).timestamp()
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if record.get("exception_info") and finished >= since:
            shutil.rmtree(result.parent)
            removed.append(result.parent.name)
    return removed


def serve(app, server: dict, agent: dict, tags: dict, walltime: int, output: Path, index: int):
    """Start model server number index, attest its GPU, and wait for one decoded token.

    Returns (sandbox, url, key). url is None when the GPU differs from the request.
    """
    results = output / "results"
    started = time.monotonic()
    sandbox, url, key = start_server(app, server, agent["model"], tags, walltime)
    rows = sandbox.exec(
        "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"
    )
    rows.wait()
    attestation = gpu_attestation(rows.stdout.read().strip().splitlines(), server)
    attestation["sandbox_id"] = sandbox.object_id
    _write_json(output / f".controller/hardware-{index}.json", attestation)
    if not attestation["verified"]:
        print(f"model server GPU differs from the request: {attestation}", file=sys.stderr)
        return sandbox, None, None
    name = served_name(server, agent["model"])
    models = wait_ready(sandbox, url, key, name, server.get("startup_timeout_seconds", 900))
    # One generated token proves the weights load and decode before Harbor starts.
    smoke = _request(
        f"{url}/v1/chat/completions",
        key,
        {
            "model": name,
            "messages": [{"role": "user", "content": "Say ok."}],
            "max_tokens": 1,
        },
        timeout=120,
    )
    _write_json(
        results / ("model-server.json" if index == 1 else f"model-server-{index}.json"),
        {
            "served_model": name,
            "sandbox_id": sandbox.object_id,
            "models": [entry.get("id") for entry in models.get("data", [])],
            "startup_seconds": round(time.monotonic() - started),
            "smoke_usage": smoke.get("usage"),
        },
    )
    return sandbox, url, key


def _stop(sandbox, log: Path) -> None:
    try:
        sandbox.terminate()
        sandbox.wait(raise_on_termination=False)
        log.write_text(sandbox.stdout.read() + sandbox.stderr.read())
    except Exception as error:  # Keep the run's own result if log capture fails.
        log.write_text(f"model server log unavailable: {error}\n")


def _terminate_tagged(app, tags: dict) -> int:
    count = 0
    for sandbox in modal.Sandbox.list(app_id=app.app_id, tags=tags):
        sandbox.terminate()
        count += 1
    return count


def _config(variable: str, path: Path) -> dict:
    """A variant's merged configuration, or the experiment file."""
    raw = os.environ.get(variable)
    return json.loads(raw) if raw else yaml.safe_load(path.read_text())


def install_packages(packages: list[str], root: Path, log: Path) -> Path:
    """Install pinned packages once per data volume, constrained to the locked runtime.

    The target is keyed by the request and the runtime, so a finished target is reused.
    """
    frozen = subprocess.run(
        ["uv", "pip", "freeze", "--python", sys.executable],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    key = hashlib.sha256(json.dumps([packages, frozen, sys.version]).encode()).hexdigest()
    target = root / "modal-pydeps" / key[:16]
    if (target / ".complete").is_file():
        return target
    staging = target.with_name(target.name + f".{os.getpid()}")
    staging.mkdir(parents=True, exist_ok=True)
    constraints = staging / "constraints.txt"
    constraints.write_text(frozen)
    with log.open("a") as stream:
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--target",
                str(staging),
                "-c",
                str(constraints),
                *packages,
            ],
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={key: value for key, value in os.environ.items() if key != "UV_INDEX_URL"},
        )
    (staging / ".complete").write_text("\n".join(packages) + "\n")
    if target.exists():
        subprocess.run(["rm", "-rf", str(staging)], check=True)
    else:
        staging.rename(target)
    return target


def prepare(runner: dict, experiment: Path, env: dict, logs: Path) -> int:
    """Run runner.yaml prepare_command before the model server starts."""
    command = runner.get("prepare_command", "")
    if not command:
        return 0
    command = command.replace("{python}", shlex.quote(sys.executable)).replace(
        "{experiment}", shlex.quote(str(experiment))
    )
    with (logs / "prepare.log").open("a") as stream:
        status = subprocess.call(
            ["bash", "-e", "-o", "pipefail", "-c", command],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if status == 0 and os.environ.get("EVAL_MODAL_DATA"):
        # The model server sandbox reads the cache this step filled.
        modal.Volume.from_name(os.environ["EVAL_MODAL_MODEL_CACHE"]).commit()
        modal.Volume.from_name(os.environ["EVAL_MODAL_DATA"]).commit()
    return status


def run(job: Path, output: Path) -> int:
    experiment = job.parent
    agent = _config("EVAL_AGENT_CONFIG", experiment / "agent/agent-config.yaml")
    runner = _config("EVAL_RUNNER_CONFIG", experiment / "runner.yaml")
    server = runner["model_server"]
    walltime = runner["walltime_seconds"]
    logs, results = output / "logs", output / "results"
    logs.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ("harbor", "modal"):
        versions[package] = importlib.metadata.version(package)
    _write_json(
        results / "runtime.json",
        {
            "packages": versions,
            "runtime_packages": runner.get("runtime_packages", []),
            "python": sys.version,
            "model": agent["model"],
        },
    )
    app = modal.App.lookup(os.environ["EVAL_MODAL_APP"], create_if_missing=True)
    tags = {RUN_TAG: os.environ["EVAL_RUN_ID"]}
    env = dict(os.environ)
    # The orchestrator Function runs this script from the unpacked repository.
    paths = [str(Path.cwd() / "src"), str(experiment / "tools")]
    sandbox = None
    try:
        if packages := runner.get("runtime_packages"):
            data = Path(os.environ.get("EVAL_DATA_ROOT", "/tmp"))
            paths.append(str(install_packages(packages, data, logs / "runtime-packages.log")))
        env["PYTHONPATH"] = os.pathsep.join(
            dict.fromkeys(filter(None, [*paths, *env.get("PYTHONPATH", "").split(os.pathsep)]))
        )
        if status := prepare(runner, experiment, env, logs):
            print(f"prepare_command failed with exit code {status}", file=sys.stderr)
            return status
        attestation = {"verified": True, "requested": {"gpu_count": 0}, "gpus": []}
        if server["mode"] == "modal":
            sandbox, url, key = serve(app, server, agent, tags, walltime, output, 1)
            if url is None:
                return 1
            env.update(OPENAI_BASE_URL=f"{url}/v1", OPENAI_API_KEY=key)
        else:
            _write_json(output / ".controller/hardware-1.json", attestation)
        command = [sys.executable, "-m", "agentic_eval.launch", str(job), "--jobs-dir", str(logs)]
        losses = []
        while True:
            status, alive_at = supervise(command, env, sandbox)
            if status is not None:
                return status
            # The server exited under Harbor: Modal preempts GPU sandboxes.
            losses.append(
                {
                    "sandbox_id": sandbox.object_id,
                    "returncode": sandbox.returncode,
                    "last_alive_at": alive_at,
                    "detected_at": time.time(),
                }
            )
            _stop(sandbox, logs / f"model-server-lost-{len(losses)}.log")
            sandbox = None
            _terminate_tagged(app, tags)
            restarts = server.get("restarts", 0)
            if len(losses) > restarts:
                _write_json(
                    results / "failure.json",
                    {
                        "type": "ModelServerLost",
                        "message": f"model server exited during evaluation {len(losses)} times; "
                        f"model_server.restarts is {restarts}",
                        "losses": losses,
                    },
                )
                # Harbor stopped before its own summary; keep the finished trials scored.
                try:
                    post_run(experiment, output)
                except ValueError as error:
                    print(error, file=sys.stderr)
                print("owned model server stopped during evaluation", file=sys.stderr)
                return 1
            losses[-1]["rerun"] = discard_failed_since(logs, alive_at)
            _write_json(results / "model-server-losses.json", {"losses": losses})
            sandbox, url, key = serve(app, server, agent, tags, walltime, output, len(losses) + 1)
            if url is None:
                return 1
            env.update(OPENAI_BASE_URL=f"{url}/v1", OPENAI_API_KEY=key)
    except Exception as error:
        _write_json(results / "failure.json", {"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        if sandbox is not None:
            _stop(sandbox, logs / "model-server.log")
        _terminate_tagged(app, tags)
        _archive(output)


def _archive(output: Path) -> None:
    with tarfile.open(output / "harbor-jobs.tar.gz", "w:gz") as archive:
        for name in ("logs", "results"):
            if (output / name).exists():
                archive.add(output / name, arcname=name)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: task.py JOB_YAML", file=sys.stderr)
        return 2
    return run(Path(args[0]).resolve(), Path(os.environ["EVAL_OUTPUT_DIR"]))


if __name__ == "__main__":
    raise SystemExit(main())
