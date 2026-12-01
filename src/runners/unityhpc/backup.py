"""Copy finished Unity runs and registered generated assets to Google Drive, then verify.

local.yaml `drive_backup` opts an experiment in. rclone does the transfer, so its remote
holds the Drive login and this code never reads a token. A backup only adds files: it never
deletes or replaces a Drive file and never changes local files other than its receipts.

Drive layout under the remote, one folder per experiment:

    <experiment>-bkup/runs/<run-id>/...                   the run's fetched artifacts
    <experiment>-bkup/assets/<kind>/<fingerprint>/...     one frozen copy per content

Each payload folder ends with BACKUP-SHA256SUMS, uploaded only after Drive reports the
same SHA-256 for every listed file; `sha256sum -c` checks a manual download. The local
receipt goes to <experiment>/output/.drive-backup/<payload>.json.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatch
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import yaml

from agentic_eval.jobs import repository_root
from agentic_eval.unity import CONTROLLER_EXCLUDES, SUBMIT_ARGS
from agentic_eval.waves.index import MANIFEST, replace_file
from runners.unityhpc.connection import local_settings_path

SUMS = "BACKUP-SHA256SUMS"
RECEIPTS = Path("output/.drive-backup")
TERMINAL = {"completed", "failed", "cancelled"}
EXCLUDES = (
    *CONTROLLER_EXCLUDES,
    ".cache",
    ".ruff_cache",
    ".mypy_cache",
    "*.sif",
    "local.yaml",
    "rclone.conf*",
    ".netrc",
    ".git-credentials",
    ".npmrc",
)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}")


class BackupError(ValueError):
    """A backup or restore cannot be verified."""


class NotEligible(ValueError):
    """The run is not a finished export yet."""


@dataclass(frozen=True)
class Settings:
    remote: str
    experiment: Path
    folder: str
    assets: dict[str, Path]


@dataclass(frozen=True)
class Payload:
    """Local files under `source` and the Drive folder they belong in."""

    name: str
    source: Path
    files: dict[str, str]
    records: dict[str, str] = field(default_factory=dict)

    def sums(self) -> str:
        return "".join(f"{digest}  {path}\n" for path, digest in sorted(self.files.items()))


def settings_for(experiment: Path) -> Settings | None:
    """Return the experiment's backup settings, or None when it has not opted in."""
    path = local_settings_path()
    local = yaml.safe_load(path.read_text()) if path.is_file() else None
    config = local.get("drive_backup") if isinstance(local, dict) else None
    if config is None:
        return None
    remote, experiments = config.get("remote"), config.get("experiments")
    if not isinstance(remote, str) or not remote or not isinstance(experiments, dict):
        raise ValueError(f"{path} drive_backup needs a remote and an experiments mapping")
    folders = [PurePosixPath(key).name for key in experiments]
    if len(set(folders)) != len(folders):
        raise ValueError(f"{path} drive_backup experiments must have distinct folder names")
    experiment = experiment.resolve()
    key = experiment.relative_to(repository_root(experiment)).as_posix()
    if key not in experiments:
        return None
    entry = experiments[key] or {}
    assets = entry.get("assets", {}) if isinstance(entry, dict) else None
    if not isinstance(assets, dict) or any(
        not isinstance(kind, str)
        or not NAME.fullmatch(kind)
        or not isinstance(folder, str)
        or not _inside(experiment, folder)
        for kind, folder in assets.items()
    ):
        raise ValueError(f"{path} drive_backup.experiments.{key}.assets maps a kind to a folder")
    return Settings(
        remote if remote.endswith((":", "/")) else remote + "/",
        experiment,
        f"{experiment.name}-bkup",
        {kind: experiment / folder for kind, folder in assets.items()},
    )


def run_payload(run: Path) -> Payload:
    """The fixed archive inventory and collection-independent run provenance."""
    manifest_path = run / MANIFEST
    if not manifest_path.is_file():
        raise NotEligible(f"{run.name} has no {MANIFEST}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("campaign_state") not in TERMINAL or not manifest.get("artifacts"):
        raise NotEligible(f"{run.name} campaign is {manifest.get('campaign_state')}")
    base = run.resolve()
    files = {}
    artifacts = {}
    for receipt in manifest["artifacts"]:
        local = (base / receipt["verified_path"]).resolve()
        if not local.is_relative_to(base):
            raise BackupError(f"{run.name} artifact is outside the run folder: {local}")
        if not local.is_file() or local.stat().st_size != receipt["size_bytes"]:
            raise BackupError(f"{run.name} artifact is missing or changed: {local}")
        relative = local.relative_to(base).as_posix()
        files[relative] = receipt["sha256"]
        artifacts[relative] = {
            "path": relative,
            "verified_path": relative,
            "size_bytes": receipt["size_bytes"],
            "sha256": receipt["sha256"],
        }
    if (run / SUBMIT_ARGS).is_file():
        files[SUBMIT_ARGS.as_posix()] = _sha256(run / SUBMIT_ARGS)
    provenance = {
        key: manifest[key]
        for key in (
            "campaign_state",
            "source_sha256",
            "request_sha256",
            "slurm_job_ids",
            "hardware_verified",
        )
        if key in manifest
    }
    name = MANIFEST.as_posix()
    content = (
        json.dumps(
            provenance
            | {
                "run_id": manifest.get("run_id", run.name),
                "unpacked": False,
                "artifacts": [artifacts[path] for path in sorted(artifacts)],
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    files[name] = _digest(content)
    return Payload(f"runs/{run.name}", run, files, {name: content})


def asset_payload(kind: str, folder: Path) -> Payload:
    """Fingerprint the regular files remaining after credential and cache exclusions."""
    if not folder.is_dir():
        raise BackupError(f"asset {kind} is not a folder: {folder}")
    files = {}
    for directory, dirs, names in os.walk(folder):
        here = Path(directory)
        dirs[:] = sorted(name for name in dirs if not _excluded(name))
        for name in sorted(names):
            path = here / name
            if _excluded(name):
                continue
            if path.is_symlink() or not path.is_file():
                raise BackupError(f"asset {kind} holds a link or special file: {path}")
            files[path.relative_to(folder).as_posix()] = _sha256(path)
    if not files:
        raise BackupError(f"asset {kind} is empty: {folder}")
    fingerprint = hashlib.sha256(Payload("", folder, files).sums().encode()).hexdigest()
    return Payload(f"assets/{kind}/{fingerprint[:16]}", folder, files)


def push(settings: Settings, payload: Payload, *, dry_run: bool = False) -> dict:
    """Copy missing files, check every Drive digest, then commit the sums file. Idempotent.

    Drive shows an upload only once it completes, so an interrupted run leaves whole files
    and the next run copies the rest. A Drive file whose digest differs is never replaced.
    """
    if dry_run:
        return _push(settings, payload, dry_run=True)
    receipt = _receipt(settings, payload.name)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with open(receipt.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = _push(settings, payload, dry_run=False)
        replace_file(receipt, json.dumps(record, indent=2) + "\n")
    return record


def _push(settings: Settings, payload: Payload, *, dry_run: bool) -> dict:
    if SUMS in payload.files:
        raise BackupError(f"{payload.name} holds a file named {SUMS}")
    destination = _destination(settings, payload.name)
    sums = payload.sums()
    remote = _listing(destination)
    committed = remote.pop(SUMS, None)
    if committed not in (None, _digest(sums)):
        raise BackupError(f"Drive {payload.name} holds other committed content; copied nothing")
    if conflicts := sorted(p for p, h in payload.files.items() if remote.get(p, h) != h):
        raise BackupError(f"Drive {payload.name} differs at {', '.join(conflicts[:5])}")
    missing = sorted(set(payload.files) - set(remote))
    record = {
        "payload": payload.name,
        "source": payload.source.as_posix(),
        "destination": destination,
        "files": len(payload.files),
        "bytes": sum(
            len(payload.records[path].encode())
            if path in payload.records
            else (payload.source / path).stat().st_size
            for path in payload.files
        ),
        "sums_sha256": _digest(sums),
        "uploaded": len(missing),
    }
    if dry_run:
        return {**record, "status": "planned"}
    if invalid := [
        path
        for path in missing
        if path not in payload.records and _sha256(payload.source / path) != payload.files[path]
    ]:
        raise BackupError(f"Local {payload.name} does not match at {', '.join(invalid[:5])}")
    _upload(payload, destination, sums, missing, committed is None)
    return {**record, "status": "verified", "verified_at": datetime.now(UTC).isoformat()}


def _upload(payload: Payload, destination: str, sums: str, missing: list, commit: bool) -> None:
    with TemporaryDirectory() as scratch:
        local_missing = [path for path in missing if path not in payload.records]
        if local_missing:
            listed = Path(scratch) / "files"
            listed.write_text("".join(path + "\n" for path in local_missing))
            _rclone("copy", payload.source, destination, "--files-from-raw", listed)
        for path in sorted(payload.records.keys() & set(missing)):
            record = Path(scratch) / Path(path).name
            record.write_text(payload.records[path], encoding="utf-8")
            _rclone("copyto", record, f"{destination}/{path}")
        remote = _listing(destination)
        if bad := sorted(p for p, h in payload.files.items() if remote.get(p) != h):
            raise BackupError(f"Drive {payload.name} does not match at {', '.join(bad[:5])}")
        if commit:
            (Path(scratch) / SUMS).write_text(sums)
            _rclone("copyto", Path(scratch) / SUMS, f"{destination}/{SUMS}")
            if _listing(destination).get(SUMS) != _digest(sums):
                raise BackupError(f"Drive {payload.name} {SUMS} does not match")


def restore(settings: Settings, name: str, target: Path) -> int:
    """Download one payload into a new folder and check it against its sums file."""
    if target.exists():
        raise BackupError(f"restore target exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    source = _destination(settings, name)
    with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as scratch:
        staging = Path(scratch) / "payload"
        _rclone("copyto", f"{source}/{SUMS}", staging / SUMS)
        expected = {}
        for line in (staging / SUMS).read_text().splitlines():
            digest, path = line.split("  ", 1)
            if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
                raise BackupError(f"{SUMS} of {name} lists a path outside it: {path}")
            expected[path] = digest
        listed = Path(scratch) / "files"
        listed.write_text("".join(path + "\n" for path in expected))
        _rclone("copy", source, staging, "--files-from-raw", listed)
        if bad := sorted(p for p, h in expected.items() if _sha256(staging / p) != h):
            raise BackupError(f"restored {name} does not match at {', '.join(bad[:5])}")
        staging.rename(target)
    return len(expected)


def backup_experiment(experiment: Path, run_ids: list[str], *, dry_run: bool = False) -> int:
    """Back up each finished run without a receipt, then each registered asset."""
    settings = settings_for(experiment)
    if settings is None:
        raise ValueError(f"{experiment} has no drive_backup entry in {local_settings_path()}")
    if bad := [run for run in run_ids if not NAME.fullmatch(run)]:
        raise ValueError(f"invalid run id: {bad[0]}")
    output = settings.experiment / "output"
    runs = (
        [output / run for run in run_ids]
        if run_ids
        else sorted(p for p in output.glob("*") if p.is_dir() and NAME.fullmatch(p.name))
    )
    payloads = [(run.name, partial(run_payload, run)) for run in runs] + [
        (f"asset {kind}", partial(asset_payload, kind, folder))
        for kind, folder in settings.assets.items()
    ]
    failed = 0
    for label, build in payloads:
        try:
            payload = build()
            if not dry_run and _verified(settings, payload):
                continue
            print(json.dumps(push(settings, payload, dry_run=dry_run)), flush=True)
        except NotEligible as exc:
            print(f"skip {exc}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"failed {label}: {exc}", file=sys.stderr, flush=True)
    return 1 if failed else 0


def backup_after_fetch(run: Path) -> None:
    """Back up a freshly fetched run if its experiment opted in. Never fails the fetch."""
    experiment = run.resolve().parent.parent
    try:
        settings = settings_for(experiment) if run.resolve().parent.name == "output" else None
        if settings is None:
            return
        record = push(settings, run_payload(run))
        print(f"drive backup verified: {record['destination']}", flush=True)
    except NotEligible as exc:
        print(f"drive backup skipped: {exc}", flush=True)
    except Exception as exc:
        print(
            f"drive backup of {run.name} failed; local results are unchanged: {exc}\n"
            f"retry: python -m runners.unityhpc.backup backup {experiment} --run-id {run.name}",
            file=sys.stderr,
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    commands = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = commands.add_subparsers(dest="command", required=True)
    text = "copy finished runs and registered assets to Google Drive and verify them"
    backup = actions.add_parser("backup", help=text, description=text)
    backup.add_argument("experiment", type=Path)
    backup.add_argument("--run-id", action="append", default=[], help="repeat; default: all")
    backup.add_argument("--dry-run", action="store_true", help="list uploads; copy nothing")
    text = "download one backed-up payload into a new folder and verify it"
    command = actions.add_parser("restore", help=text, description=text)
    command.add_argument("experiment", type=Path)
    command.add_argument("payload", help="runs/<run-id> or assets/<kind>/<fingerprint>")
    command.add_argument("--to", type=Path, required=True, help="a folder that does not exist")
    args = commands.parse_args(argv)
    try:
        if args.command == "backup":
            return backup_experiment(args.experiment, args.run_id, dry_run=args.dry_run)
        settings = settings_for(args.experiment)
        if settings is None:
            raise ValueError(f"{args.experiment} has no drive_backup entry")
        print(f"restored {restore(settings, args.payload, args.to)} verified files to {args.to}")
        return 0
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2


def _verified(settings: Settings, payload: Payload) -> bool:
    receipt = _receipt(settings, payload.name)
    if not receipt.is_file():
        return False
    record = json.loads(receipt.read_text())
    return (
        record.get("status") == "verified"
        and record.get("destination") == _destination(settings, payload.name)
        and record.get("sums_sha256") == _digest(payload.sums())
    )


def _destination(settings: Settings, name: str) -> str:
    return f"{settings.remote}{settings.folder}/{name}"


def _receipt(settings: Settings, name: str) -> Path:
    return settings.experiment / RECEIPTS / f"{name}.json"


def _listing(destination: str) -> dict[str, str]:
    """SHA-256 of every file under the Drive folder; empty when the folder is absent."""
    result = _rclone(
        "lsjson", "-R", "--files-only", "--hash", "--hash-type", "sha256", destination, check=False
    )
    if result.returncode == 3:  # rclone: directory not found
        return {}
    if result.returncode:
        raise BackupError(f"rclone lsjson {destination}: {result.stderr.strip()[-500:]}")
    listing = {}
    for item in json.loads(result.stdout):
        if item["Path"] in listing:
            raise BackupError(f"Drive {destination} holds two files named {item['Path']}")
        listing[item["Path"]] = (item.get("Hashes") or {}).get("sha256", "")
    return listing


def _rclone(*args, check: bool = True) -> subprocess.CompletedProcess:
    command = ["rclone", *map(str, args), "--contimeout", "10s", "--timeout", "1m"]
    if args[0] in {"copy", "copyto"}:
        command += ["--immutable", "--checksum", "--retries", "5"]
    result = subprocess.run(command, capture_output=True, text=True)
    if check and result.returncode:
        raise BackupError(f"rclone {args[0]} failed: {result.stderr.strip()[-500:]}")
    return result


def _inside(experiment: Path, folder: str) -> bool:
    """An asset is a folder inside the experiment and outside its run output."""
    path = (experiment / folder).resolve()
    return path.is_relative_to(experiment) and not (
        path == experiment or path.is_relative_to(experiment / "output")
    )


def _excluded(name: str) -> bool:
    return any(fnmatch(name, pattern) for pattern in EXCLUDES)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
