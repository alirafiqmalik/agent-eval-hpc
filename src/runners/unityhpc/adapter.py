"""Translate portable execution requests into the existing campaign contract."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from datetime import datetime
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlencode

from runners.budget import Budget
from runners.interface import (
    ExecutionConflictError,
    ExecutionNotFoundError,
    ExecutionRequest,
    request_digest,
)
from runners.unityhpc.backup import backup_after_fetch
from runners.unityhpc.client import Client, ControllerError
from runners.unityhpc.connection import load_connection

# Optional profile keys for controller-managed storage. Each one enters the declaration
# only when the profile sets it. The controller decides whether the values are acceptable.
# An omitted result_storage stays omitted, so earlier campaigns keep their request identity.
MANAGED_KEYS = (
    "project_id",
    "storage_bytes",
    "result_bytes",
    "result_storage",
    "assets",
    "asset_sha256",
)
RESULT_STORAGE = ("auto", "gdrive", "local")
# The profile key tasks.<task_id> may set these fields of the tasks this runner declares.
TASK_IDS = frozenset({"evaluation", "model-server"})
TASK_KEYS = frozenset({"container", "checkpoints"})
DIGEST = re.compile(r"[0-9a-f]{64}")


def _name(value: object) -> bool:
    return type(value) is str and value != ""


def _stored_path(value: object) -> bool:
    """A relative path in the form the controller stores, so that attestation matches."""
    if not _name(value) or value == "." or any(c in value for c in "\0\r\n"):
        return False
    path = PurePosixPath(value)
    return str(path) == value and not path.is_absolute() and ".." not in path.parts


def _managed_fields(config: dict) -> tuple[dict, dict]:
    """Check the profile before the caller records a submission attempt."""
    fields = {key: config[key] for key in MANAGED_KEYS if key in config}
    if "project_id" in fields and not _name(fields["project_id"]):
        raise ValueError("connection project_id must be a nonempty string")
    for key in ("storage_bytes", "result_bytes"):
        if key in fields and (type(fields[key]) is not int or fields[key] < 1):
            raise ValueError(f"connection {key} must be a positive integer")
    if "result_storage" in fields and fields["result_storage"] not in RESULT_STORAGE:
        raise ValueError(f"connection result_storage must be one of {list(RESULT_STORAGE)}")
    assets = fields.get("assets", [])
    if type(assets) is not list or not all(map(_name, assets)) or len(set(assets)) < len(assets):
        raise ValueError("connection assets must be a list of distinct names")
    pins = fields.get("asset_sha256", {})
    if (
        type(pins) is not dict
        or set(pins) != set(assets)
        or not all(type(digest) is str and DIGEST.fullmatch(digest) for digest in pins.values())
    ):
        raise ValueError(
            "connection asset_sha256 must give one 64-digit lowercase hex digest "
            "for each name in assets"
        )
    settings = config.get("tasks", {})
    if (
        type(settings) is not dict
        or settings.keys() - TASK_IDS
        or any(type(value) is not dict or value.keys() - TASK_KEYS for value in settings.values())
    ):
        raise ValueError(
            f"connection tasks may set only {sorted(TASK_KEYS)} for {sorted(TASK_IDS)}"
        )
    for task_id, values in settings.items():
        where = f"connection tasks.{task_id}"
        if "container" in values and values["container"] not in assets:
            raise ValueError(f"{where}.container must name a declared asset")
        checkpoints = values.get("checkpoints", [])
        if type(checkpoints) is not list or not all(map(_stored_path, checkpoints)):
            raise ValueError(f"{where}.checkpoints must list normalized relative paths")
    return fields, settings


class UnityRunner:
    # The controller compares the spec and source digest under its campaign lock.
    # An existing identity returns the same campaign or rejects changed inputs.
    idempotent_submit = True
    # The controller inventories every non-excluded file in the bundle. Keep
    # local caches, generated results, and the guide symlinks out of uploads.
    BUNDLE_EXCLUDES = [
        ".cache",
        ".temp",
        ".cursor",
        ".ruff_cache",
        "artifacts",
        "experiments/*/output",
        "experiments/private/*/raw",
        "experiments/private/*/offline",
        "experiments/private/*/notes",
        "experiments/*/sandbox/*.sif",
        "src/runners/unityhpc/connections/local.yaml",
        "AGENTS.md",
        "CLAUDE.md",
    ]

    def __init__(self, config: Path, budget: Budget | None = None):
        self.config = load_connection(config)
        self._managed, self._task_settings = _managed_fields(self.config)
        # Managed campaigns require an operator decision after a transport failure.
        self.retry_transport_errors = not (self._managed or self._task_settings)
        if not Path(self.config["runtime_root"]).is_absolute():
            raise ValueError("Unity runtime_root must be an absolute path")
        download_limit = self.config["download_limit_gib"]
        if download_limit is not None and (
            type(download_limit) not in (int, float)
            or not math.isfinite(download_limit)
            or download_limit < 0
        ):
            raise ValueError("download limit must be nonnegative GiB or null")
        self.client = Client(
            self.config["controller_url"],
            int(os.environ.get("UNITYHPC_CONTROLLER_TIMEOUT", self.config["timeout_seconds"])),
            retry_reads=self.retry_transport_errors,
            max_download_bytes=None if download_limit is None else int(download_limit * 1024**3),
        )
        limits = self.config["allocation_limits"]
        project = next(
            (
                parent
                for parent in Path(__file__).resolve().parents
                if (parent / "pyproject.toml").is_file()
            ),
            Path.cwd().resolve(),
        )
        self.budget = budget or Budget(
            project / ".cache/budget.json",
            gpu_hours=limits["gpu_hours"],
            cpu_hours=limits["cpu_hours"],
        )

    def declaration(self, request: ExecutionRequest) -> dict:
        if task_list := request.environment.get("EVAL_TASK_LIST"):
            path = Path(task_list)
            if any(
                fnmatchcase(parent.as_posix(), pattern)
                for parent in (path, *path.parents)
                for pattern in self.BUNDLE_EXCLUDES
            ):
                raise ValueError(f"task list is excluded from the Unity bundle: {task_list}")
        hw = request.hardware
        download_limit = self.client.max_download_bytes
        resources = {
            "gpu_count": hw["gpu_count"],
            "cpus": hw["allocated_cpus"],
            "memory_mb": hw["allocated_memory_mb"],
            "walltime_seconds": request.walltime_seconds,
            "partitions": self.config["partitions" if hw["gpu_count"] else "cpu_partitions"],
        }
        if hw["gpu_count"] > 0:
            gpu_type = self.config["gpu_type"]
            gpu_tokens = set(re.findall(r"[a-z0-9]+", gpu_type.lower()))
            name_tokens = set(re.findall(r"[a-z0-9]+", hw["gpu_name"].lower()))
            if not gpu_tokens or not gpu_tokens <= name_tokens:
                raise ValueError(f"connection gpu_type {gpu_type} does not match {hw['gpu_name']}")
            resources.update(
                gpu_type=self.config["gpu_type"],
                constraint=self.config["constraint"],
                expected_gpu_name=hw["gpu_name"],
                expected_gpu_memory_mb=hw["gpu_memory_mb"],
                gpu_memory_tolerance_mb=hw.get("gpu_memory_tolerance_mb", 0),
            )
            if self.config.get("gpu_request_by_constraint"):
                resources["gpu_request_by_constraint"] = True
        if self.config.get("nodelist"):
            resources["nodelist"] = self.config["nodelist"]
        if self.config.get("qos"):
            resources["qos"] = self.config["qos"]
        task = {
            "task_id": "evaluation",
            "model_class": hw["id"],
            "argv": list(request.argv),
            "env": {
                "EVAL_RUNTIME_ROOT": self.config["runtime_root"],
                "EVAL_ALLOCATED_CPUS": str(hw["allocated_cpus"]),
                "EVAL_ALLOCATED_MEMORY_MB": str(hw["allocated_memory_mb"]),
                "EVAL_DOWNLOAD_LIMIT_BYTES": (
                    "unlimited" if download_limit is None else str(download_limit)
                ),
                **request.environment,
            },
            "resources": resources,
            "outputs": list(request.outputs),
            "depends_on": [],
        }
        if data_root := self.config.get("data_root"):
            task["env"]["EVAL_DATA_ROOT"] = data_root
        if any(k.startswith("HPC_") for k in task["env"]):
            raise ValueError("controller-owned environment cannot be overridden")
        tasks = [task]
        runtime = json.loads(request.environment.get("EVAL_RUNNER_CONFIG", "{}"))
        if worker := runtime.get("model_server", {}).get("remote_worker"):
            # One controller campaign owns both architectures and their artifacts.
            # The ARM GPU task serves inference; the x86 task runs Harbor/Verus.
            server_task = copy.deepcopy(task)
            server_task.update(
                task_id="model-server",
                argv=[
                    str(Path(self.config["server_runtime_root"]) / ".venv/bin/python"),
                    "src/runners/unityhpc/jobs/remote_server.py",
                    "serve",
                ],
                outputs=["server-runtime.json", "model-server.log"],
            )
            server_task["env"]["EVAL_RUNTIME_ROOT"] = self.config["server_runtime_root"]
            task["model_class"] = worker["id"]
            task["resources"] = {
                "gpu_count": 0,
                "cpus": worker["allocated_cpus"],
                "memory_mb": worker["allocated_memory_mb"],
                "walltime_seconds": request.walltime_seconds,
                "partitions": self.config["cpu_partitions"],
                "constraint": "x86_64",
                **({"qos": self.config["qos"]} if self.config.get("qos") else {}),
            }
            task["env"].update(
                EVAL_MODEL_SERVER_MODE="external",
                EVAL_ALLOCATED_CPUS=str(worker["allocated_cpus"]),
                EVAL_ALLOCATED_MEMORY_MB=str(worker["allocated_memory_mb"]),
            )
            tasks.append(server_task)
        for task in tasks:
            task.update(copy.deepcopy(self._task_settings.get(task["task_id"], {})))
        return {
            "schema_version": 1,
            "campaign_id": request.id,
            **copy.deepcopy(self._managed),
            "bundle": {
                "path": str(request.bundle.resolve()),
                "exclude": self.BUNDLE_EXCLUDES,
            },
            "max_concurrent": len(tasks),
            "max_attempts": request.max_attempts,
            "tasks": tasks,
        }

    def _plan(self, declaration: dict) -> dict:
        plan = self.client.json("POST", "/api/v1/campaigns/plan", declaration)
        # Older controllers ignore pins. Require exactly one matching row per asset.
        if pins := declaration.get("asset_sha256"):
            assets = plan.get("assets") if isinstance(plan, dict) else None
            if (
                not isinstance(assets, list)
                or len(assets) != len(pins)
                or not all(isinstance(row, dict) and _name(row.get("name")) for row in assets)
                or {row["name"]: row.get("sha256") for row in assets} != pins
            ):
                raise ValueError("controller plan does not confirm the pinned assets")
        return plan

    def plan(self, request: ExecutionRequest) -> dict:
        return self._plan(self.declaration(request))

    def submit(self, request: ExecutionRequest) -> dict:
        declaration = self.declaration(request)
        creating = False
        try:
            if declaration.get("assets"):
                self._plan(declaration)
            self.budget.reserve(
                request.id,
                request.hardware["gpu_count"],
                request.walltime_seconds,
                request.max_attempts,
            )
            creating = True
            return self.client.json("POST", "/api/v1/campaigns", declaration)["campaign"]
        except ControllerError as exc:
            if creating and (exc.status in (400, 403, 404, 422) or exc.confirmed_unavailable):
                self.budget.release_unsubmitted(request.id)
            if exc.status == 409:
                raise ExecutionConflictError(str(exc)) from exc
            raise

    def status(self, identity: str) -> dict:
        try:
            return self.client.json("GET", f"/api/v1/campaigns/{identity}")["campaign"]
        except ControllerError as error:
            if error.status == 404:
                raise ExecutionNotFoundError(identity) from error
            raise

    def cancel(self, identity: str) -> dict:
        response = self.client.json("POST", f"/api/v1/campaigns/{identity}/cancel", {})
        return response.get("campaign", response)

    def attest(self, request: ExecutionRequest, observation: dict) -> dict:
        """Match controller-normalized controls and the complete source inventory."""
        expected = self.declaration(request)
        # The portable controller fills this default even for CPU allocations.
        for task in expected["tasks"]:
            task["resources"].setdefault("constraint", "")
        plan = self.plan(request)
        source = plan.get("bundle", {}).get("sha256")
        source_valid = type(source) is str and re.fullmatch(r"[a-f0-9]{64}", source) is not None
        spec = observation.get("spec")
        normalized = (
            {k: v for k, v in spec.items() if k not in {"backend", "bundle_manifest"}}
            if type(spec) is dict
            else None
        )
        request_hash = hashlib.sha256(
            json.dumps(
                {"spec": expected, "source_sha256": source},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        matched = (
            observation.get("id") == request.id
            and normalized == expected
            and source_valid
            and spec.get("bundle_manifest", {}).get("sha256") == source
            and observation.get("request_hash") == request_hash
        )
        return {
            "matched": bool(matched),
            "request_sha256": request_digest(request),
            "controller_request_sha256": request_hash,
            "controller_source_sha256": source,
            "source": "controller-normalized-request-and-source-inventory",
        }

    def fetch(self, identity: str, destination: Path) -> list[dict]:
        status = self.status(identity)
        receipts = []
        for task in status.get("tasks", []):
            artifacts = task.get("artifacts") or {}
            for receipt in [*artifacts.get("files", []), *artifacts.get("controller_files", [])]:
                receipts.append(self.client.download(receipt, destination / task["task_id"]))
        self._settle_terminal(status, receipts)
        return receipts

    def _project_id(self) -> str:
        if "project_id" not in self._managed:
            raise ValueError("connection has no project_id; project results need one")
        return self._managed["project_id"]

    def results(self, limit: int | None = None) -> list[dict]:
        """List every managed attempt of this project, following next_cursor to the end."""
        rows, after = [], None
        while True:
            query = {"project_id": self._project_id()}
            if limit is not None:
                query["limit"] = limit
            if after is not None:
                query["after"] = after
            page = self.client.json("GET", "/api/v1/results?" + urlencode(query))
            rows.extend(page["results"])
            after = page.get("next_cursor")
            if after is None:
                return rows

    def read(self, identity: str, task_id: str, attempt: int, path: str, destination: Path) -> dict:
        """Download one published file, bound to its project, attempt, size and SHA-256.

        The receipt comes from the project listing, not from today's storage preference,
        so the same call reads controller-local and Drive results.
        """
        project = self._project_id()
        if type(attempt) is not int or attempt < 1 or not _stored_path(path):
            raise ValueError("read needs a positive attempt and a normalized relative path")
        matches = [
            item
            for row in self.results()
            if row.get("project_id") == project
            and (row.get("campaign_id"), row.get("task_id"), row.get("attempt"))
            == (identity, task_id, attempt)
            for item in row.get("files", [])
            if item.get("path") == path
        ]
        if len(matches) != 1:
            raise ExecutionNotFoundError(
                f"{project}/{identity}/{task_id}/a{attempt}/{path} has no single published receipt"
            )
        receipt = matches[0]
        if type(receipt.get("sha256")) is not str or not DIGEST.fullmatch(receipt["sha256"]):
            raise ValueError("controller receipt has no SHA-256 digest")
        query = urlencode(
            {"project_id": project, "task_id": task_id, "attempt": attempt, "path": path}
        )
        route = f"api/v1/campaigns/{quote(identity, safe='')}/artifacts?{query}"
        return self.client.download(
            {
                "project_id": project,
                "campaign_id": identity,
                "task_id": task_id,
                "attempt": attempt,
                "path": path,
                "size_bytes": receipt["size_bytes"],
                "sha256": receipt["sha256"],
                "download_url": route,
            },
            destination,
        )

    def backup(self, run: Path) -> None:
        """Copy a fetched run to Google Drive when local.yaml drive_backup lists it."""
        backup_after_fetch(run)

    def _settle_terminal(self, status: dict, receipts: list[dict]) -> None:
        if not self.budget.path.exists() or status["id"] not in json.loads(
            self.budget.path.read_text()
        ):
            return
        # Multiple attempts need separate accounting records. Keep their full hold.
        if (
            status.get("state") not in ("completed", "failed", "cancelled")
            or status.get("spec", {}).get("max_attempts") != 1
            or len(status.get("tasks", [])) != 1
        ):
            return
        task = status["tasks"][0]
        observation = task.get("observation") or {}
        terminal = {
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
            "NODE_FAIL",
            "PREEMPTED",
        }
        if (
            task.get("attempt") != 1
            or observation.get("source") != "ACCOUNTING"
            or observation.get("state") not in terminal
            or observation.get("job_id") != task.get("job_id")
        ):
            return
        elapsed = observation.get("elapsed_seconds")
        if not isinstance(elapsed, int) or elapsed < 0:
            return
        try:
            duration = (
                datetime.fromisoformat(observation["end"])
                - datetime.fromisoformat(observation["start"])
            ).total_seconds()
        except (ValueError, KeyError, TypeError):
            return
        if abs(duration - elapsed) > 2:
            return
        receipt = next((r for r in receipts if r["path"] == ".controller/hardware-1.json"), None)
        if receipt is None:
            return
        attestation = json.loads(Path(receipt["verified_path"]).read_text())
        resources = task["spec"]["resources"]
        if (
            attestation.get("verified") is not True
            or attestation.get("job_id") != task["job_id"]
            or attestation.get("requested") != resources
            or len(attestation.get("gpus", [])) != resources["gpu_count"]
        ):
            return
        evidence = {
            "backend": "unityhpc",
            "job_id": task["job_id"],
            "state": observation["state"],
            "start": observation["start"],
            "end": observation["end"],
            "hardware_receipt_sha256": receipt["sha256"],
        }
        self.budget.settle(status["id"], resources["gpu_count"], elapsed, evidence)
