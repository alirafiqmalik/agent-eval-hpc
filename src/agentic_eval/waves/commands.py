"""The waves command: plan, index, status, and reconcile."""

from __future__ import annotations

import json
import os
from argparse import Namespace
from math import isfinite
from pathlib import Path

from agentic_eval.jobs import CONFIG_ENV, DEFAULT_CONNECTIONS
from agentic_eval.waves.config import WavesConfig, load_config
from agentic_eval.waves.coverage import (
    active_phase,
    attribute,
    gpu_counts,
    phase_coverage,
    phase_report,
    phase_state,
)
from agentic_eval.waves.index import (
    ExcludedRuns,
    IndexReport,
    iter_rows,
    replace_file,
    update_index,
)
from agentic_eval.waves.inflight import IN_FLIGHT, KINDS, StatusFn, submitted_runs
from agentic_eval.waves.plan import build_plan, load_plan, write_plan
from agentic_eval.waves.reconcile import Reconciled, reconcile
from runners.discovery import load_runner

ROW_FIELDS = (
    "run_id",
    "gpu_name",
    "verified",
    "benchmark",
    "task",
    "trial",
    "method",
    "import_path",
    "model",
    "scored",
    "started_at",
    "finished_at",
    "superseded",
)
# These change which tasks a job selects, and so the plan and the tasks of submitted runs.
SELECTION_ENV = ("EVAL_SHARD", "EVAL_TASK_LIST", *CONFIG_ENV.values())


def runner_status(root: Path) -> StatusFn:
    """Ask each run's own runner. After a transport failure, stop asking that runner."""
    runners: dict = {}
    broken: dict = {}

    def status(run_id: str, receipt: dict) -> dict:
        name = receipt.get("runner", "unityhpc")
        config = root / (receipt.get("runner_config") or DEFAULT_CONNECTIONS[name])
        key = (name, config)
        if key in broken:
            raise RuntimeError(f"not asked after an earlier failure: {broken[key]}")
        try:
            if key not in runners:
                runners[key] = load_runner(root, name, config)
            return runners[key].status(run_id)
        except (OSError, RuntimeError) as exc:
            broken[key] = exc
            raise

    return status


def add_waves_parser(actions) -> None:
    command = actions.add_parser("waves", help="plan, index, and fill an experiment's waves")
    steps = command.add_subparsers(dest="step", required=True)
    helps = {
        "plan": "freeze the benchmark chunks into a new plan file",
        "index": "index fetched trials with the GPU that ran them",
        "status": "show results, work in flight, and missing results per phase",
        "reconcile": "write the next campaigns and print their submit commands; submits nothing",
    }
    for name, text in helps.items():
        step = steps.add_parser(name, help=text, description=text)
        step.add_argument(
            "--config", type=Path, required=True, help="experiments/<name>/waves.yaml"
        )
        step.add_argument(
            "--experiment", type=Path, help="experiment folder (default: the config's)"
        )
        if name == "plan":
            step.add_argument("--out", type=Path, help="new plan file (default: waves/plan.json)")
            continue
        step.add_argument("--cache-root", type=Path, help="index root (default: .cache/waves)")
        step.add_argument("--json", action="store_true", help="print JSON")
        if name == "index":
            continue
        step.add_argument("--plan", type=Path, help="plan file (default: waves/plan.json)")
        step.add_argument(
            "--waves", type=int, default=1, help="incomplete waves to open (default 1)"
        )
        if name == "status":
            step.add_argument("--phase", help="phase to show in detail (default: the active one)")
        else:
            step.add_argument(
                "--out", type=Path, help="campaign folders (default: waves/campaigns)"
            )
            step.add_argument(
                "--dry-run", action="store_true", help="preserve the saved remainder wait times"
            )
            step.add_argument(
                "--ignore-unreadable",
                action="store_true",
                help="write campaigns although some submitted runs cannot be mapped to tasks",
            )


def _table(header: list[str], rows: list[list]) -> str:
    cells = [header, *[["-" if value is None else str(value) for value in row] for row in rows]]
    widths = [max(len(row[column]) for row in cells) for column in range(len(header))]
    numeric = [rows and all(isinstance(row[i], int) for row in rows) for i in range(len(header))]
    return "\n".join(
        "  ".join(
            cell.rjust(width) if right else cell.ljust(width)
            for cell, width, right in zip(row, widths, numeric, strict=True)
        ).rstrip()
        for row in cells
    )


def _ranges(waves: list[int]) -> str:
    spans: list[list[int]] = []
    for wave in waves:
        if spans and wave == spans[-1][1] + 1:
            spans[-1][1] = wave
        else:
            spans.append([wave, wave])
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in spans) or "none"


def _few(names: list[str], limit: int = 10) -> str:
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return " ".join(names[:limit]) + more


def _gpu_table(rows: list[dict]) -> str:
    return _table(
        ["gpu", "device", "rows", "scored", "unverified", "runs"],
        [
            [r["gpu"], r["gpu_name"], r["rows"], r["scored"], r["unverified"], r["runs"]]
            for r in rows
        ],
    )


def index_report(
    config: WavesConfig, report: IndexReport, rows: list[dict], excluded: ExcludedRuns
) -> dict:
    return {
        "experiment": config.name,
        "runs": report.runs,
        "scanned": report.scanned,
        "unchanged": report.unchanged,
        "excluded_runs": excluded.runs,
        "excluded_rows": excluded.rows,
        "missing_runs": report.missing,
        "failed_runs": report.failed,
        "superseded_rows": report.superseded,
        "lost_shards": report.lost,
        "unverified_runs": sorted(
            {row["run_id"] for row in rows if row.get("verified") is not True}
        ),
        "gpus": gpu_counts(config, rows),
    }


def _index_notes(report: dict) -> list[str]:
    lines = []
    if report["excluded_runs"]:
        lines.append(
            f"note: run filter excluded {report['excluded_runs']} indexed runs "
            f"and {report['excluded_rows']} rows"
        )
    if missing := report["missing_runs"]:
        lines.append(f"note: archives vanished for {len(missing)} runs, rows kept: {_few(missing)}")
    if superseded := report["superseded_rows"]:
        counts = ", ".join(f"{run} {count}" for run, count in superseded.items())
        lines.append(f"note: new archives lack rows of older ones, kept as superseded: {counts}")
    if unverified := report["unverified_runs"]:
        lines.append(
            f"note: {len(unverified)} runs have rows without a verified hardware record: "
            + _few(unverified)
        )
    if lost := report["lost_shards"]:
        lines.append(f"warning: index shards are gone for {len(lost)} runs: {_few(lost)}")
    lines += [
        f"warning: cannot read {run}: {error}" for run, error in report["failed_runs"].items()
    ]
    return lines


def index_text(report: dict) -> str:
    lines = [
        f"{report['experiment']}: {report['runs']} runs with archives, "
        f"{len(report['scanned'])} scanned, {report['unchanged']} unchanged",
        *_index_notes(report),
        _gpu_table(report["gpus"]),
    ]
    return "\n".join(lines)


def warnings(report: dict) -> list[str]:
    """Rows and runs that can make reconcile repeat results or leave them out."""
    lines = _index_notes(report["index"])
    if outside := report["rows_outside_plan"]:
        reasons = ", ".join(f"{reason} {count}" for reason, count in outside.items())
        lines.append(f"note: rows outside the plan: {reasons}")
    if untagged := report["untagged_rows"]:
        lines.append(f"warning: {untagged} rows in the plan have no GPU, so no phase counts them")
    runs, notes = report["submitted_runs"], report["run_notes"]
    for kind in ("unreadable", "unknown", "not indexed"):
        lines += [f"warning: {kind} run {run}: {notes.get(run, '')}" for run in runs[kind][:10]]
        if len(runs[kind]) > 10:
            lines.append(f"warning: and {len(runs[kind]) - 10} more {kind} runs")
    if found := runs["not found"]:
        lines.append(
            f"note: the controller has no campaign for {len(found)} old receipts: {_few(found)}"
        )
    if ignored := runs["ignored"]:
        lines.append(f"note: {len(ignored)} submitted runs are on no phase GPU and runner")
    return lines


def status_report(config, plan, index, rows, skipped, submitted, coverages, waves) -> dict:
    active = active_phase(coverages)
    report = {
        "experiment": config.name,
        "plan_sha256": plan["sha256"],
        "config_changed": plan["config_sha256"] != config.sha256,
        "waves": len(plan["waves"]),
        "pending_benchmarks": config.pending_benchmarks,
        "index": index,
        "rows_outside_plan": dict(sorted(skipped.items())),
        "untagged_rows": sum(row.get("gpu_name") is None for row in rows),
        "submitted_runs": {
            kind: sorted(run.run_id for run in submitted if run.kind == kind) for kind in KINDS
        },
        "run_notes": {
            run.run_id: run.note
            for run in sorted(submitted, key=lambda run: run.run_id)
            if run.note and run.kind not in ("not found", "ended", "ignored")
        },
        "gpus": gpu_counts(config, rows),
        "phases": [
            phase_report(config, coverage, phase_state(coverage, coverages, active), waves)
            for coverage in coverages
        ],
    }
    report["warnings"] = warnings(report)
    return report


def status_text(report: dict, phase: str | None = None) -> str:
    lines = [
        f"{report['experiment']}: plan {report['plan_sha256'][:12]} with {report['waves']} waves",
        *(
            ["note: the config changed after the plan was written"]
            if report["config_changed"]
            else []
        ),
        f"index: {report['index']['runs']} runs with archives",
        *report["warnings"],
    ]
    if pending := report["pending_benchmarks"]:
        lines.append(
            "pending benchmarks: " + ", ".join(f"{b} ({state})" for b, state in pending.items())
        )
    runs = report["submitted_runs"]
    lines.append("submitted runs: " + ", ".join(f"{len(ids)} {kind}" for kind, ids in runs.items()))
    lines += [f"  {kind}: {_few(runs[kind])}" for kind in IN_FLIGHT if runs[kind]]
    phases = report["phases"]
    lines += [
        "",
        _table(
            ["phase", "state", "covered by", "runs on", "incomplete waves"],
            [
                [
                    p["name"],
                    p["state"],
                    ",".join(p["covered_by"]),
                    p["run_on"],
                    _ranges(p["incomplete_waves"]),
                ]
                for p in phases
            ],
        ),
    ]
    if phase is None:
        chosen = next((p for p in phases if p["state"] == "active"), phases[-1])
    else:
        chosen = next((p for p in phases if p["name"] == phase), None)
        if chosen is None:
            raise ValueError(f"unknown phase: {phase}")
    last = chosen["open_waves"]
    lines += [
        "",
        f"phase {chosen['name']}: waves 1-{last} of {report['waves']} open",
        _table(
            ["benchmark", "method", "planned", "done", "in flight", "unknown", "missing"],
            [
                [
                    r["benchmark"],
                    r["method"],
                    r["planned"],
                    r["done"],
                    r["in_flight"],
                    r["unknown"],
                    r["missing"],
                ]
                for r in chosen["benchmarks"]
            ],
        ),
        "",
        _table(
            ["wave", "benchmark", "tasks", "all done", "missing pairs", "in flight pairs"],
            [
                [
                    c["wave"],
                    c["benchmark"],
                    c["tasks"],
                    c["complete_tasks"],
                    c["missing_pairs"],
                    c["in_flight_pairs"],
                ]
                for c in sorted(chosen["chunks"], key=lambda c: c["wave"])
                if c["wave"] <= last
            ],
        ),
        "",
        "rows in the plan by GPU",
        _gpu_table(report["gpus"]),
    ]
    return "\n".join(lines)


def reconcile_text(result: Reconciled, notes: list[str]) -> str:
    lines = [f"# {line}" for line in notes]
    if not result.campaigns:
        return "\n".join([*lines, f"# {result.note}"])
    tasks = sum(len(c.tasks) for c in result.campaigns)
    pairs = sum(len(c.tasks) * len(c.methods) for c in result.campaigns)
    count = len(result.campaigns)
    lines.append(
        f"# phase {result.phase}, waves {_ranges(result.waves)}: {count} campaigns, "
        f"{tasks} tasks, {pairs} results. Submit in this order; the last is the most urgent."
    )
    for c in result.campaigns:
        state = "new folder" if c.new else "folder exists"
        lines.append(
            f"# {c.run_id}: wave {c.wave} {c.benchmark}, {len(c.tasks)} tasks x "
            f"{', '.join(c.methods)} on {c.gpu} (~{c.estimated_minutes:g} min, {state})"
        )
        lines.append(c.command)
    return "\n".join(lines)


def _print(value: dict | list, text: str, as_json: bool) -> None:
    print(json.dumps(value, indent=2) if as_json else text)


def _bundle_note(config: WavesConfig, path: Path) -> list[str]:
    """Files written in the repository change the Unity bundle that fetch checks."""
    path = path.resolve()
    if not path.is_relative_to(config.root) or path.is_relative_to(config.root / ".cache"):
        return []
    return [
        f"note: new files under {path.relative_to(config.root)} change this tree's Unity "
        "bundle, so a fetch here of runs submitted before them can fail its bundle check"
    ]


def run_waves(args: Namespace) -> int:
    if found := [name for name in SELECTION_ENV if name in os.environ]:
        raise ValueError(f"unset {', '.join(found)} first; they change which tasks a job selects")
    try:
        return _run_waves(args)
    except OSError as exc:
        # The CLI prints a ValueError on one line, for example for a read-only --out.
        raise ValueError(str(exc)) from exc


def _run_waves(args: Namespace) -> int:
    config = load_config(args.config, args.experiment)
    if args.step == "plan":
        out = args.out or config.plan_path
        if out.exists():
            raise ValueError(f"plan file exists: {out}; pass --out with a new path")
        plan = build_plan(config)
        write_plan(plan, out)
        print(f"wrote {out}: sha256 {plan['sha256'][:12]}, {len(plan['waves'])} waves")
        for name, entry in plan["benchmarks"].items():
            sizes = [len(chunk) for chunk in entry["chunks"]]
            print(f"  {name}: {entry['tasks']} tasks in chunks of {sizes}")
        for name, state in config.pending_benchmarks.items():
            print(f"  {name}: pending ({state})")
        for line in _bundle_note(config, out):
            print(line)
        return 0
    if args.step != "index" and args.waves < 1:
        raise ValueError("--waves must be at least 1")
    if getattr(args, "phase", None) and all(p.name != args.phase for p in config.phases):
        raise ValueError(f"unknown phase: {args.phase}")
    plan = None if args.step == "index" else load_plan(args.plan or config.plan_path, config)
    index = config.index_path(args.cache_root)
    report = update_index(config.experiment, config.root, index)
    excluded = ExcludedRuns()
    rows = list(iter_rows(index, ROW_FIELDS, runs=config.runs, excluded=excluded))
    summary = index_report(config, report, rows, excluded)
    if plan is None:
        _print(summary, index_text(summary), args.json)
        return 0
    attributed, skipped = attribute(config, plan, rows)
    # A run fetched after this index pass holds back its results until the next pass.
    status = runner_status(config.root)
    submitted = submitted_runs(config, status, report.keys, index / "runner-states.json")
    coverages = [
        phase_coverage(config, plan, attributed, submitted, phase) for phase in config.phases
    ]
    summary = status_report(
        config, plan, summary, attributed, skipped, submitted, coverages, args.waves
    )
    if args.step == "status":
        _print(summary, status_text(summary, args.phase), args.json)
        return 0
    unreadable = summary["submitted_runs"]["unreadable"]
    if unreadable and not args.ignore_unreadable:
        raise ValueError(
            f"cannot tell which tasks {len(unreadable)} submitted runs hold: {_few(unreadable)}. "
            "See waves status, then fix them or pass --ignore-unreadable"
        )
    out = args.out or config.campaigns_path
    wait_path = index / "remainder-wait.json"
    waits = {}
    if config.campaign.target_minutes and wait_path.is_file():
        saved = json.loads(wait_path.read_text())
        if isinstance(saved, dict):
            waits = {k: v for k, v in saved.items() if type(v) in (int, float) and isfinite(v)}
    result = reconcile(
        config, plan, coverages, out, args.waves, rows=attributed, deferred_since=waits
    )
    if config.campaign.target_minutes and not args.dry_run and result.deferred_since != waits:
        replace_file(wait_path, json.dumps(result.deferred_since or {}, sort_keys=True) + "\n")
    notes = summary["warnings"]
    if any(c.new for c in result.campaigns):
        notes = [*notes, *_bundle_note(config, out)]
    campaigns = [
        {
            "run_id": c.run_id,
            "phase": c.phase,
            "gpu": c.gpu,
            "wave": c.wave,
            "benchmark": c.benchmark,
            "methods": list(c.methods),
            "tasks": len(c.tasks),
            "estimated_minutes": c.estimated_minutes,
            "folder": str(c.folder),
            "new": c.new,
            "command": c.command,
        }
        for c in result.campaigns
    ]
    value = {
        "phase": result.phase,
        "waves": result.waves,
        "note": result.note,
        "warnings": notes,
        "campaigns": campaigns,
    }
    _print(value, reconcile_text(result, notes), args.json)
    return 0
