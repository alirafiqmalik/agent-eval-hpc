"""Build a private DeepSpecs judge round from collected Harbor trials."""

import argparse
import json
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path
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


def collect(run_dirs):
    answers = defaultdict(dict)
    duplicates = Counter()
    models = set()
    for run in run_dirs:
        for path, files in iter_run_trials(run):
            result = json.loads(files["result.json"])
            model = ((result.get("config") or {}).get("agent") or {}).get("model_name")
            condition = (result.get("agent_info") or {}).get("name")
            if model and condition in CONDITIONS:
                models.add(model)
            if not model or condition not in CONDITIONS:
                continue
            system = f"{model}|{condition}"
            if "verifier/details.json" not in files or "agent/answer.json" not in files:
                continue
            details = json.loads(files["verifier/details.json"])
            if details.get("benchmark") != "deepspecs":
                continue
            text = json.loads(files["agent/answer.json"]).get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            item = details["id"]
            if system in answers[item]:
                # Reruns repeat a whole task; the first answer in run order wins, as in
                # `agentic-eval report --dedupe`.
                duplicates[system] += 1
                continue
            answers[item][system] = text
    systems = {f"{model}|{condition}" for model in models for condition in CONDITIONS}
    return answers, systems, dict(duplicates)


def comparisons(systems, anchor):
    scheduled = set()
    for system in systems:
        model, condition = system.rsplit("|", 1)
        if condition != "closed-book":
            scheduled.add(tuple(sorted((system, f"{model}|closed-book"))))
        if condition == "telco-rag":
            scheduled.add(tuple(sorted((system, f"{model}|basic-rag"))))
        if system != anchor:
            scheduled.add(tuple(sorted((system, anchor))))
    return sorted(scheduled)


def write_task(directory, row, answers, scheduled, anchor):
    labels = {system: f"c{number:02d}" for number, system in enumerate(sorted(answers), 1)}
    mapping = {label: system for system, label in labels.items()}
    pairs = [[labels[a], labels[b]] for a, b in scheduled if a in labels and b in labels]
    pointwise = list(mapping)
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
    oracle = {
        "pairs": [
            dict(a=a, b=b, order=order, verdict=verdict, raw_excerpt="")
            for a, b in pairs
            for order, verdict in (("ab", "A"), ("ba", "B"))
        ],
        "pointwise": [dict(label=label, score=5) for label in pointwise],
    }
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


def make_tasks(run_dirs, private, round_name, anchor=DEFAULT_ANCHOR):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", round_name):
        raise ValueError("Round must be a single directory name")
    answers, systems, duplicates = collect(run_dirs)
    if not answers:
        raise ValueError("No nonempty DeepSpecs candidate answers in the collected logs")
    systems.add(anchor)
    scheduled = comparisons(systems, anchor)
    rows = {}
    for line in (private / "offline/deepspecs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        item = row["id"]
        if not re.fullmatch(r"deepspecs-[0-9]{3}", item) or item in rows:
            raise ValueError(f"Invalid or duplicate DeepSpecs item {item!r}")
        rows[item] = row
    if unknown := answers.keys() - rows.keys():
        raise ValueError(f"No reference for DeepSpecs items {sorted(unknown)}")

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
            if available:
                count_pairs += write_task(stage / item, row, available, scheduled, anchor)
        manifest = dict(
            anchor=anchor,
            systems=sorted(systems),
            reference_items=len(rows),
            tasks=len(answers),
            comparisons=count_pairs,
            skipped_comparisons=len(scheduled) * len(rows) - count_pairs,
            missing_candidates=sum(missing.values()),
            missing_by_system=dict(missing),
            missing_by_item=missing_items,
            duplicate_answers_ignored=duplicates,
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--round", required=True)
    parser.add_argument("--private-dir", default=DEFAULT_PRIVATE, type=Path)
    parser.add_argument("--anchor", help="MODEL:CONDITION")
    args = parser.parse_args()
    anchor = DEFAULT_ANCHOR
    if args.anchor is not None:
        model, _, condition = args.anchor.rpartition(":")
        if not model or condition not in CONDITIONS:
            parser.error("--anchor must be MODEL:CONDITION")
        anchor = f"{model}|{condition}"
    print(make_tasks(args.run_dirs, args.private_dir, args.round, anchor))


if __name__ == "__main__":
    main()
