"""Generate Harbor tasks from the offline benchmark datasets."""

import argparse
import json
import re
import shlex
import shutil
from pathlib import Path

from download import DEFAULT_PRIVATE, read_jsonl, write_changed

EXPERIMENT = Path(__file__).resolve().parents[1]
VERIFIER = EXPERIMENT / "tools/verifier"
IMAGE = "experiments/Telecom-QA-basicRAG/sandbox/sandbox.sif"
BENCHMARKS = {"teleqna": 5, "deepspecs": 3}
TASK_CONFIG = f"""version = "1.0"

[agent]
timeout_sec = 900.0

[verifier]
timeout_sec = 120.0

[environment]
docker_image = "{IMAGE}"
cpus = 1
memory_mb = 1024

[metadata]
"""


def render_instruction(row):
    public = {key: row[key] for key in ("id", "benchmark", "kind", "question", "options")}
    text = row["question"]
    if row["options"] is not None:
        choices = "\n".join(f"{option['id']}. {option['text']}" for option in row["options"])
        text += f"\n\n{choices}\n\nWrite only the option number."
    # A literal fence in a question must remain data in the fenced payload.
    text = text.replace("```", "&#96;&#96;&#96;")
    payload = json.dumps(public, ensure_ascii=False).replace("`", r"\u0060")
    return f"{text}\n\n```json\n{payload}\n```\n"


def write_task(path, row, grade_template, test_script):
    expected = {
        key: row[key] for key in ("id", "benchmark", "category", "kind", "answer_id", "reference")
    }
    options = tuple(option["id"] for option in row["options"] or ())
    gold = f"Answer option {row['answer_id']}" if row["kind"] == "mcq" else row["reference"]
    answer = shlex.quote(json.dumps({"text": gold}, ensure_ascii=False))
    files = {
        "instruction.md": render_instruction(row),
        "task.toml": TASK_CONFIG
        + "".join(
            f"{key} = {json.dumps(row[key], ensure_ascii=False)}\n"
            for key in ("benchmark", "category", "kind")
        ),
        "tests/test.sh": test_script,
        "tests/grade.py": grade_template.replace("OPTION_IDS = ()", f"OPTION_IDS = {options!r}", 1),
        "tests/expected.json": json.dumps(expected, ensure_ascii=False) + "\n",
        "solution/solve.sh": (
            '#!/bin/sh\nset -eu\nlogs="${TELECOM_LOGS_DIR:-/logs}"\n'
            'mkdir -p "$logs/agent"\n'
            f'printf "%s\\n" {answer} > "$logs/agent/answer.json"\n'
        ),
        "environment/.gitkeep": "",
    }
    for name, content in files.items():
        target = path / name
        write_changed(target, content.encode())
        if name.endswith(".sh") and target.stat().st_mode & 0o777 != 0o755:
            target.chmod(0o755)


def generate(private, limit=None, ids=None):
    grade_template = (VERIFIER / "grade.py").read_text()
    test_script = (VERIFIER / "test.sh").read_text()
    selections = {}
    for benchmark, width in BENCHMARKS.items():
        rows = read_jsonl(private / f"offline/{benchmark}.jsonl")
        ids_seen = set()
        for row in rows:
            name = row["id"]
            if (
                row["benchmark"] != benchmark
                or not re.fullmatch(rf"{benchmark}-[0-9]{{{width}}}", name)
                or name in ids_seen
            ):
                raise ValueError(f"Invalid or duplicate {benchmark} task id {name!r}")
            ids_seen.add(name)
        selections[benchmark] = [row for row in rows if ids is None or row["id"] in ids][:limit]

    if ids is not None:
        missing = ids - {row["id"] for rows in selections.values() for row in rows}
        if missing:
            raise ValueError(f"Unselected task ids: {', '.join(sorted(missing))}")

    for benchmark, rows in selections.items():
        destination = private / "tasks" / benchmark
        destination.mkdir(parents=True, exist_ok=True)
        desired = {row["id"] for row in rows}
        for row in rows:
            write_task(destination / row["id"], row, grade_template, test_script)
        if limit is None and ids is None:
            for path in destination.iterdir():
                if path.is_dir() and path.name not in desired and (path / "task.toml").is_file():
                    shutil.rmtree(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir", type=Path, default=DEFAULT_PRIVATE)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="maximum tasks per benchmark")
    selection.add_argument("--ids", nargs="+", help="generate these task IDs")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    generate(args.private_dir, limit=args.limit, ids=set(args.ids) if args.ids else None)


if __name__ == "__main__":
    main()
