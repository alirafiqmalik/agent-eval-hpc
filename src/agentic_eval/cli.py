"""Run a Harbor job locally, or submit the same file to Unity or Modal."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_eval.analysis.report import add_report_parser, run_report
from agentic_eval.jobs import (
    DEFAULT_CONNECTIONS,
    EffectiveRun,
    add_selection_args,
    validate_experiment,
)
from agentic_eval.launch import run_job, unpack_run, write_evaluation_manifest
from agentic_eval.unity import runner_request, submission_for, validate_runner
from agentic_eval.waves.commands import add_waves_parser, run_waves
from runners.discovery import load_runner
from runners.interface import ExecutionNotFoundError
from runners.modalcloud.adapter import check_runner


def _runner(root: Path, args):
    config = args.runner_config or root / DEFAULT_CONNECTIONS[args.runner]
    return load_runner(root, args.runner, config)


def _validate_runner(run: EffectiveRun, runner: str | None) -> None:
    """Check runner.yaml for the chosen runner, or the one its model server names."""
    server = run.runner.get("model_server")
    mode = server.get("mode") if isinstance(server, dict) else None
    if runner == "modal" or (runner is None and mode == "modal"):
        check_runner(run.runner)
    else:
        validate_runner(run.runner)


def _add_runner_args(command: argparse.ArgumentParser, *, job: bool) -> None:
    if job:
        command.add_argument("job", type=Path)
    command.add_argument("--run-id", required=True)
    command.add_argument("--runner", default="unityhpc", choices=sorted(DEFAULT_CONNECTIONS))
    command.add_argument(
        "--runner-config",
        type=Path,
        help="connection profile (default: the runner's connections/config.yaml)",
    )


def parser() -> argparse.ArgumentParser:
    commands = argparse.ArgumentParser(
        description="Run Harbor jobs locally, on Unity HPC, or Modal"
    )
    actions = commands.add_subparsers(dest="command", required=True)
    validate = actions.add_parser("validate", help="check a Harbor job file and its tasks")
    validate.add_argument("job", type=Path)
    add_selection_args(validate)
    run = actions.add_parser("run", help="run a Harbor job in the local sandbox")
    run.add_argument("job", type=Path)
    add_selection_args(run)
    run.add_argument("--run-id", required=True)
    run.add_argument("--base-url", default=None)
    for name in ("plan", "submit"):
        command = actions.add_parser(name)
        _add_runner_args(command, job=True)
        add_selection_args(command)
        command.add_argument("--walltime-seconds", type=int)
    for name in ("status", "cancel", "fetch"):
        command = actions.add_parser(name)
        _add_runner_args(command, job=False)
        if name == "fetch":
            command.add_argument(
                "--no-unpack", action="store_true", help="keep the fetched archive"
            )
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--job", type=Path)
            command.add_argument("--walltime-seconds", type=int)
            add_selection_args(command)
    results = actions.add_parser(
        "results", help="list this project's published Unity attempts (all pages)"
    )
    results.add_argument("--runner", default="unityhpc", choices=("unityhpc",))
    results.add_argument("--runner-config", type=Path, help="profile that sets project_id")
    read = actions.add_parser(
        "read", help="download one verified result file of one attempt by project scope"
    )
    _add_runner_args(read, job=False)
    read.set_defaults(runner="unityhpc")
    read.add_argument("--task-id", required=True)
    read.add_argument("--attempt", type=int, required=True)
    read.add_argument("--path", required=True, help="relative output path in the attempt")
    read.add_argument("--output", type=Path, required=True, help="local folder for the file")
    add_report_parser(actions)
    add_waves_parser(actions)
    return commands


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "report":
            print(run_report(args))
            return 0
        if args.command == "waves":
            return run_waves(args)
        root = Path.cwd()
        if args.command == "results":
            for row in _runner(root, args).results():
                print(json.dumps(row, sort_keys=True))
            return 0
        if args.command == "read":
            if args.runner != "unityhpc":
                raise ValueError("read supports only the unityhpc runner")
            receipt = _runner(root, args).read(
                args.run_id, args.task_id, args.attempt, args.path, args.output
            )
            print(json.dumps(receipt, sort_keys=True))
            return 0
        if args.command in {"status", "cancel"}:
            runner = _runner(root, args)
            print(getattr(runner, args.command)(args.run_id))
            return 0
        selection = dict(variant=args.variant, shard=args.shard, task_list=args.task_list)
        if args.command in {"validate", "run", "plan"}:
            run = EffectiveRun.load(
                args.job,
                runner_config=getattr(args, "runner_config", None),
                runner_name=getattr(args, "runner", "unityhpc"),
                **selection,
            )
            _validate_runner(run, getattr(args, "runner", None))
            if args.command == "validate":
                validate_experiment(args.job, run=run)
                print(f"valid {args.job}")
                return 0
            if args.command == "run":
                logs = run.path.parent / "output" / args.run_id / "logs"
                return run_job(args.job, logs, args.base_url, run=run)
            runner = load_runner(root, args.runner, run.connection)
            request = runner_request(
                root, args.job, args.run_id, args.runner, args.walltime_seconds, run=run
            )
            print(runner.plan(request))
            return 0
        submission = submission_for(
            root,
            args.run_id,
            job=args.job,
            runner_config=args.runner_config,
            walltime_seconds=args.walltime_seconds,
            output=getattr(args, "output", None),
            runner=args.runner,
            **selection,
        )
        runner = (
            load_runner(root, args.runner, submission.run.connection)
            if submission
            else _runner(root, args)
        )
        if args.command == "fetch":
            recorded = submission and submission.receipt.is_file()
            backup = getattr(runner, "backup", None)
            needs_manifest = args.no_unpack or backup is not None
            campaign = runner.status(args.run_id) if recorded or needs_manifest else {}
            if recorded and not runner.attest(submission.request, campaign)["matched"]:
                raise ValueError("submission does not match the controller campaign")
            receipts = runner.fetch(args.run_id, args.output)
            print(receipts)
            has_archive = any(r.get("path", "").endswith("harbor-jobs.tar.gz") for r in receipts)
            if args.no_unpack and not has_archive:
                raise ValueError("campaign has no Harbor results archive")
            if not args.no_unpack:
                unpack_run(args.output)
            if needs_manifest and has_archive:
                job = submission.run.path if submission else args.job
                write_evaluation_manifest(
                    args.output, args.run_id, job, campaign, receipts, unpacked=not args.no_unpack
                )
            if backup is not None:
                backup(args.output)
            return 0
        assert submission is not None
        submission.record()
        print(runner.submit(submission.request))
        return 0
    except (ValueError, FileNotFoundError, ExecutionNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
