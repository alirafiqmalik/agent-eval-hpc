"""Build a private DeepSpecs judge round from collected Harbor trials."""

import argparse
import hashlib
import json
import math
import re
import shlex
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from agentic_eval.analysis.collect import iter_run_trials

HERE = Path(__file__).resolve().parent
DEFAULT_PRIVATE = HERE.parents[3] / "experiments/private/telecom-qa"
DEFAULT_ANCHOR = "Qwen/Qwen3-32B|closed-book"
CONDITIONS = ("closed-book", "basic-rag", "telco-rag")
TASK_CONFIG = """version = "1.0"

[agent]
timeout_sec = 900.0

[verifier]
timeout_sec = 120.0

[environment]
docker_image = "experiments/Telecom-QA-basicRAG/sandbox/sandbox.sif"
cpus = 1
memory_mb = 1024

[metadata]
benchmark = "deepspecs-judge"
kind = "judge"
"""


def collect(run_dirs, new_conditions=(), *, full_round=False, snapshot_sha256=None):
    answers = defaultdict(dict)
    duplicates = Counter()
    models = set()
    requested_systems = set()
    conditions = {*CONDITIONS, *new_conditions}
    for run in run_dirs:
        for _, files in iter_run_trials(run):
            result = json.loads(files["result.json"])
            model = ((result.get("config") or {}).get("agent") or {}).get("model_name")
            condition = (result.get("agent_info") or {}).get("name")
            if model and condition in CONDITIONS:
                models.add(model)
            if not model or not condition or (not full_round and condition not in conditions):
                continue
            system = f"{model}|{condition}"
            if full_round or condition in new_conditions:
                requested_systems.add(system)
            if "verifier/details.json" not in files or "agent/answer.json" not in files:
                continue
            details = json.loads(files["verifier/details.json"])
            if details.get("benchmark") != "deepspecs":
                continue
            text = json.loads(files["agent/answer.json"]).get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            item = details["id"]
            if snapshot_sha256 is not None:
                trace = json.loads(files.get("agent/rag_trace.json", b"{}"))
                if trace.get("snapshot_sha256") != snapshot_sha256:
                    raise ValueError(f"{run}: {item} {system} used a different evidence snapshot")
            if system in answers[item]:
                # Reruns repeat a whole task; the first answer in run order wins, as in
                # `agentic-eval report --dedupe`.
                duplicates[system] += 1
                continue
            answers[item][system] = text
    systems = (
        requested_systems
        if full_round or new_conditions
        else {f"{model}|{condition}" for model in models for condition in CONDITIONS}
    )
    return answers, systems, dict(duplicates)


def full_comparisons(systems, anchor):
    by_model = defaultdict(list)
    for system in sorted(systems):
        by_model[system.rsplit("|", 1)[0]].append(system)
    scheduled = {pair for group in by_model.values() for pair in combinations(group, 2)}
    scheduled.update(tuple(sorted((system, anchor))) for system in systems if system != anchor)
    return sorted(scheduled)


def comparisons(systems, anchor, incremental=False):
    scheduled = set()
    for system in systems:
        model, condition = system.rsplit("|", 1)
        if condition != "closed-book":
            scheduled.add(tuple(sorted((system, f"{model}|closed-book"))))
        if condition == "telco-rag" or incremental:
            scheduled.add(tuple(sorted((system, f"{model}|basic-rag"))))
        if system != anchor:
            scheduled.add(tuple(sorted((system, anchor))))
    return sorted(scheduled)


def write_task(directory, row, answers, scheduled, anchor, point_systems):
    labels = {system: f"c{number:02d}" for number, system in enumerate(sorted(answers), 1)}
    mapping = {label: system for system, label in labels.items()}
    pairs = [[labels[a], labels[b]] for a, b in scheduled if a in labels and b in labels]
    pointwise = [label for label, system in mapping.items() if system in point_systems]
    public = dict(
        id=row["id"],
        question=row["question"],
        reference=row["reference"],
        candidates=[dict(label=label, text=answers[system]) for label, system in mapping.items()],
        comparisons=pairs,
        pointwise=pointwise,
    )
    expected = dict(
        id=row["id"],
        benchmark="deepspecs-judge",
        anchor=anchor,
        systems=mapping,
        comparisons=pairs,
        pointwise=pointwise,
    )
    if "rubric" in row:
        public["rubric"] = row["rubric"]
        expected["rubric_sha256"] = row["rubric_sha256"]
    oracle = {
        "pairs": [
            dict(a=a, b=b, order=order, verdict=verdict, raw_excerpt="")
            for a, b in pairs
            for order, verdict in (("ab", "A"), ("ba", "B"))
        ],
        "pointwise": [dict(label=label, score=5) for label in pointwise],
    }
    if "rubric_sha256" in expected:
        oracle["rubric_sha256"] = expected["rubric_sha256"]
    payload = json.dumps(public, ensure_ascii=False).replace("`", r"\u0060")
    files = {
        "instruction.md": f"```json\n{payload}\n```\n",
        "task.toml": TASK_CONFIG,
        "tests/test.sh": (HERE.parent / "verifier/test.sh").read_text(),
        "tests/grade.py": (HERE / "grade.py").read_text(),
        "tests/expected.json": json.dumps(expected, ensure_ascii=False) + "\n",
        "solution/solve.sh": (
            '#!/bin/sh\nset -eu\nlogs="${TELECOM_LOGS_DIR:-/logs}"\n'
            'mkdir -p "$logs/agent"\n'
            f'printf "%s\\n" {shlex.quote(json.dumps(oracle))} > "$logs/agent/judgments.json"\n'
        ),
        "environment/.gitkeep": "",
    }
    for name, content in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        if path.suffix == ".sh":
            path.chmod(0o755)
    return len(pairs)


def load_rubrics(path, rows, eligible):
    import sys

    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    from telco_rag.judge import rubric_criteria, rubric_key, rubric_sha256

    rubrics = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        item = record["id"]
        if item not in rows or item in rubrics:
            raise ValueError(f"Unknown or duplicate rubric item {item}")
        row = rows[item]
        if record["question_reference_sha256"] != rubric_key(row["question"], row["reference"]):
            raise ValueError(f"Rubric question/reference mismatch for {item}")
        rubric = record["rubric"]
        rubric_criteria(rubric)
        rubrics[item] = {"rubric": rubric, "rubric_sha256": rubric_sha256(rubric)}
    if missing := sorted(eligible - rubrics.keys()):
        raise ValueError(f"Missing rubrics for DeepSpecs items {missing}")
    return rubrics


def make_tasks(
    run_dirs,
    private,
    round_name,
    anchor=DEFAULT_ANCHOR,
    *,
    new_conditions=(),
    full_round=False,
    repeat_fraction=None,
    repeat_seed=0,
    rubrics_path=None,
    snapshot_sha256=None,
):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", round_name):
        raise ValueError("Round must be a single directory name")
    if any(
        condition in CONDITIONS or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", condition)
        for condition in new_conditions
    ):
        raise ValueError("New conditions must be distinct from the original conditions")
    if full_round and new_conditions:
        raise ValueError("Full and incremental rounds are mutually exclusive")
    if repeat_fraction is not None and not 0 < repeat_fraction <= 1:
        raise ValueError("Repeat fraction must be in (0, 1]")
    answers, systems, duplicates = collect(
        run_dirs, new_conditions, full_round=full_round, snapshot_sha256=snapshot_sha256
    )
    if new_conditions:
        point_systems = systems
        scheduled = comparisons(point_systems, anchor, incremental=True)
        systems = point_systems | {system for pair in scheduled for system in pair}
        eligible = {item for item, values in answers.items() if point_systems & values.keys()}
    else:
        systems.add(anchor)
        point_systems = systems
        scheduled = (
            full_comparisons(systems, anchor) if full_round else comparisons(systems, anchor)
        )
        eligible = answers.keys()
    if not eligible:
        raise ValueError("No nonempty DeepSpecs candidate answers for the requested conditions")
    rows = {}
    for line in (private / "offline/deepspecs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        item = row["id"]
        if not re.fullmatch(r"deepspecs-[0-9]{3}", item) or item in rows:
            raise ValueError(f"Invalid or duplicate DeepSpecs item {item!r}")
        rows[item] = row
    if unknown := eligible - rows.keys():
        raise ValueError(f"No reference for DeepSpecs items {sorted(unknown)}")
    if rubrics_path is not None:
        rubrics = load_rubrics(rubrics_path, rows, eligible)
        for item in eligible:
            rows[item].update(rubrics[item])

    destination = private / "judge" / round_name
    if destination.exists():
        raise FileExistsError(f"Judge round already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    missing = Counter(dict.fromkeys(sorted(systems), 0))
    missing_items = {}
    count_pairs = 0
    with TemporaryDirectory(prefix=".build-", dir=destination.parent) as temporary:
        stage = Path(temporary) / round_name
        for item, row in sorted(rows.items()):
            available = answers.get(item, {})
            if absent := sorted(systems - available.keys()):
                missing.update(absent)
                missing_items[item] = absent
            if item in eligible:
                if new_conditions:
                    relevant = point_systems | {
                        system
                        for a, b in scheduled
                        if a in available and b in available
                        for system in (a, b)
                    }
                    available = {
                        system: text for system, text in available.items() if system in relevant
                    }
                count_pairs += write_task(
                    stage / item, row, available, scheduled, anchor, point_systems
                )
        manifest = dict(
            anchor=anchor,
            systems=sorted(systems),
            reference_items=len(rows),
            tasks=len(eligible),
            comparisons=count_pairs,
            skipped_comparisons=len(scheduled) * len(rows) - count_pairs,
            missing_candidates=sum(missing.values()),
            missing_by_system=dict(missing),
            missing_by_item=missing_items,
            duplicate_answers_ignored=duplicates,
        )
        if rubrics_path is not None:
            manifest["rubric_items"] = len(eligible)
        if snapshot_sha256 is not None:
            manifest["snapshot_sha256"] = snapshot_sha256
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if repeat_fraction is not None:
            count = math.ceil(len(eligible) * repeat_fraction)
            selected = Random(repeat_seed).sample(sorted(eligible), count)
            (stage / "repeat-tasks.txt").write_text(
                "".join(f"{item}\n" for item in sorted(selected))
            )
        stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--round", required=True)
    parser.add_argument("--private-dir", default=DEFAULT_PRIVATE, type=Path)
    parser.add_argument("--anchor", help="MODEL:CONDITION")
    parser.add_argument("--rubrics", type=Path, help="Frozen Appendix A.6 rubrics in JSONL format")
    parser.add_argument("--snapshot", type=Path, help="Require runs from this evidence manifest")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--new-condition", action="append", default=[], metavar="NAME")
    mode.add_argument(
        "--full-round", action="store_true", help="compare every condition within each model"
    )
    parser.add_argument(
        "--repeat-fraction", type=float, help="write a seeded subset to repeat-tasks.txt"
    )
    parser.add_argument("--repeat-seed", type=int, default=0)
    args = parser.parse_args()
    anchor = DEFAULT_ANCHOR
    if args.anchor is not None:
        model, _, condition = args.anchor.rpartition(":")
        if not model or not condition or (not args.full_round and condition not in CONDITIONS):
            parser.error("--anchor must be MODEL:CONDITION")
        anchor = f"{model}|{condition}"
    print(
        make_tasks(
            args.run_dirs,
            args.private_dir,
            args.round,
            anchor,
            new_conditions=args.new_condition,
            full_round=args.full_round,
            repeat_fraction=args.repeat_fraction,
            repeat_seed=args.repeat_seed,
            rubrics_path=args.rubrics,
            snapshot_sha256=(
                hashlib.sha256(args.snapshot.read_bytes()).hexdigest() if args.snapshot else None
            ),
        )
    )


if __name__ == "__main__":
    main()
