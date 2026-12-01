import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml

from agentic_eval.launch import write_evaluation_manifest
from runners.unityhpc import backup

pytestmark = pytest.mark.skipif(shutil.which("rclone") is None, reason="needs rclone")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "experiments/private/demo/tasks/t0").mkdir(parents=True)
    (root / "experiments/private/demo/tasks/t0/task.toml").write_text("[metadata]\n")
    (root / "pyproject.toml").write_text("")
    drive = tmp_path / "drive"
    local = tmp_path / "local.yaml"
    local.write_text(
        yaml.safe_dump(
            {
                "drive_backup": {
                    "remote": str(drive),
                    "experiments": {"experiments/private/demo": {"assets": {"tasks": "tasks"}}},
                }
            }
        )
    )
    (tmp_path / "rclone.conf").write_text("")
    monkeypatch.setenv("UNITYHPC_LOCAL_CONFIG", str(local))
    monkeypatch.setenv("RCLONE_CONFIG", str(tmp_path / "rclone.conf"))
    return root / "experiments/private/demo", drive / "demo-bkup"


def _run(experiment: Path, name: str = "r1", state: str = "completed") -> Path:
    run = experiment / "output" / name
    artifacts = []
    for path, data in {
        "evaluation/harbor-jobs.tar.gz": b"archive",
        "evaluation/.controller/hardware-1.json": b'{"verified": true}',
    }.items():
        (run / path).parent.mkdir(parents=True, exist_ok=True)
        (run / path).write_bytes(data)
        artifacts.append(
            {"verified_path": str(run / path), "sha256": _sha(data), "size_bytes": len(data)}
        )
    (run / "results").mkdir()
    (run / "results/submit-args.json").write_text("{}")
    (run / "results/evaluation-manifest.json").write_text(
        json.dumps({"campaign_state": state, "artifacts": artifacts})
    )
    (run / "jobs/trial/result.json").parent.mkdir(parents=True)
    (run / "jobs/trial/result.json").write_text("derived from the archive")
    return run


def _files(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()
    }


def test_run_backup_round_trips_and_repeats_as_no_op(repo, tmp_path):
    experiment, drive = repo
    run = _run(experiment)
    local_before = _files(run)

    assert backup.backup_experiment(experiment, []) == 0

    copy = drive / "runs/r1"
    assert set(_files(copy)) == {
        "evaluation/harbor-jobs.tar.gz",
        "evaluation/.controller/hardware-1.json",
        "results/submit-args.json",
        "results/evaluation-manifest.json",
        backup.SUMS,
    }
    receipt = json.loads((experiment / "output/.drive-backup/runs/r1.json").read_text())
    assert receipt["status"] == "verified" and receipt["uploaded"] == 4
    assert _files(run) == local_before

    drive_before = {p: p.stat().st_mtime_ns for p in copy.rglob("*")}
    assert backup.backup_experiment(experiment, ["r1"]) == 0
    assert {p: p.stat().st_mtime_ns for p in copy.rglob("*")} == drive_before

    settings = backup.settings_for(experiment)
    assert backup.restore(settings, "runs/r1", tmp_path / "restored") == 4
    assert _files(tmp_path / "restored") == _files(copy)


def test_interrupted_backup_resumes_with_the_missing_files(repo):
    experiment, drive = repo
    run = _run(experiment)
    (drive / "runs/r1/evaluation").mkdir(parents=True)
    shutil.copy(run / "evaluation/harbor-jobs.tar.gz", drive / "runs/r1/evaluation")

    record = backup.push(backup.settings_for(experiment), backup.run_payload(run))

    assert record["uploaded"] == 3
    assert (drive / "runs/r1" / backup.SUMS).is_file()


def test_receipt_does_not_skip_a_different_destination(repo, tmp_path):
    experiment, drive = repo
    _run(experiment)
    assert backup.backup_experiment(experiment, ["r1"]) == 0
    config_path = backup.local_settings_path()
    document = yaml.safe_load(config_path.read_text())
    replacement = tmp_path / "replacement"
    document["drive_backup"]["remote"] = str(replacement)
    config_path.write_text(yaml.safe_dump(document))
    assert backup.backup_experiment(experiment, ["r1"]) == 0
    assert _files(drive / "runs/r1") == _files(replacement / "demo-bkup/runs/r1")


@pytest.mark.parametrize("score_first", [False, True])
def test_scoring_and_refetch_keep_one_immutable_backup(repo, tmp_path, score_first):
    experiment, drive = repo
    run = _run(experiment)
    path = run / backup.MANIFEST
    campaign = {"state": "completed", "tasks": [{"state": "completed", "job_id": "1"}]}
    artifacts = json.loads(path.read_text())["artifacts"]
    summary = {"expected_total": 1, "total": 1, "passed": 1, "complete": True, "errors": 0}

    def collect(scored, unpacked):
        write_evaluation_manifest(
            run,
            run.name,
            None,
            campaign,
            artifacts,
            summary=summary if scored else None,
            unpacked=unpacked,
        )
        return backup.push(backup.settings_for(experiment), backup.run_payload(run))

    assert collect(score_first, score_first)["uploaded"] == 4
    committed = _files(drive / "runs/r1")
    assert collect(not score_first, True)["uploaded"] == 0
    assert _files(drive / "runs/r1") == committed
    assert json.loads(path.read_text())["complete"] is True
    target = tmp_path / "restored"
    assert backup.restore(backup.settings_for(experiment), "runs/r1", target) == 4
    assert backup.run_payload(target).files == backup.run_payload(run).files


def test_differing_drive_file_is_kept_and_nothing_is_committed(repo):
    experiment, drive = repo
    run = _run(experiment)
    stale = drive / "runs/r1/evaluation/harbor-jobs.tar.gz"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"other bytes")

    assert backup.backup_experiment(experiment, ["r1"]) == 1

    assert stale.read_bytes() == b"other bytes"
    assert not (drive / "runs/r1" / backup.SUMS).exists()
    assert not (experiment / "output/.drive-backup/runs/r1.json").exists()
    assert (run / "evaluation/harbor-jobs.tar.gz").read_bytes() == b"archive"


def test_corrupt_local_archive_is_rejected_before_upload(repo):
    experiment, drive = repo
    run = _run(experiment)
    archive = run / "evaluation/harbor-jobs.tar.gz"
    archive.write_bytes(b"badcopy")
    assert backup.backup_experiment(experiment, ["r1"]) == 1
    assert not (drive / "runs/r1").exists()
    archive.write_bytes(b"archive")
    assert backup.backup_experiment(experiment, ["r1"]) == 0
    assert (drive / "runs/r1/evaluation/harbor-jobs.tar.gz").read_bytes() == b"archive"


def test_changed_run_never_replaces_its_committed_backup(repo):
    experiment, drive = repo
    run = _run(experiment)
    assert backup.backup_experiment(experiment, []) == 0
    committed = _files(drive / "runs/r1")
    (run / "results/submit-args.json").write_text('{"changed": true}')

    with pytest.raises(backup.BackupError, match="other committed content"):
        backup.push(backup.settings_for(experiment), backup.run_payload(run))

    assert _files(drive / "runs/r1") == committed


def test_live_runs_and_other_experiments_are_left_alone(repo, tmp_path):
    experiment, drive = repo
    _run(experiment, "live", state="running")
    other = experiment.parent / "other"
    unlisted = _run(other)

    assert backup.backup_experiment(experiment, []) == 0
    backup.backup_after_fetch(unlisted)

    assert not (drive / "runs").exists()
    assert not (drive.parent / "other-bkup").exists()


def test_assets_back_up_once_per_content_without_secrets_or_caches(repo):
    experiment, drive = repo
    tasks = experiment / "tasks"
    (tasks / "t1/__pycache__").mkdir(parents=True)
    (tasks / "t1/task.toml").write_text("[metadata]\n")
    (tasks / "t1/__pycache__/x.pyc").write_bytes(b"cache")
    (tasks / "t1/.env").write_text("TOKEN=secret")
    (tasks / "t1/id.key").write_text("secret")

    assert backup.backup_experiment(experiment, []) == 0
    (copy,) = (drive / "assets/tasks").iterdir()
    assert set(_files(copy)) == {"t0/task.toml", "t1/task.toml", backup.SUMS}

    (tasks / "t2").mkdir()
    (tasks / "t2/task.toml").write_text("[metadata]\n")
    assert backup.backup_experiment(experiment, []) == 0
    assert len(list((drive / "assets/tasks").iterdir())) == 2
    assert set(_files(copy)) == {"t0/task.toml", "t1/task.toml", backup.SUMS}


def test_failed_backup_after_fetch_keeps_the_fetch_successful(repo, monkeypatch, capsys):
    experiment, _ = repo
    run = _run(experiment)
    local = Path(backup.local_settings_path())
    config = yaml.safe_load(local.read_text())
    config["drive_backup"]["remote"] = "missing-remote:"
    local.write_text(yaml.safe_dump(config))

    backup.backup_after_fetch(run)

    assert "local results are unchanged" in capsys.readouterr().err
    assert not (experiment / "output/.drive-backup/runs/r1.json").exists()
