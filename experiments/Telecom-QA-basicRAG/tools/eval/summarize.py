"""Report scored and missing telecom trials from Harbor job logs."""

import json
import sys
from collections import Counter
from pathlib import Path

AGENT_NAMES = {
    "telco_rag.agent:ClosedBookAgent": "closed-book",
    "telco_rag.agent:BasicRagAgent": "basic-rag",
    "telco_rag.agent:TelcoRagAgent": "telco-rag",
}
SCORE_KEYS = {"teleqna": "reward", "deepspecs": "answered"}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def agent_name(config):
    path = config.get("import_path")
    return AGENT_NAMES.get(path, path) or config.get("name")


def summarize(run_dir):
    logs = run_dir / "logs"
    groups = {}
    missing = []
    missing_locks = []
    contaminated = []
    for job_dir in sorted(path for path in logs.glob("*") if path.is_dir()):
        lock = read_json(job_dir / "lock.json")
        if not lock.get("trials"):
            missing_locks.append(job_dir.name)
            continue
        expected = Counter(
            (agent_name(trial["agent"]), trial["task"]["name"]) for trial in lock["trials"]
        )
        scores = {}
        for result_path in sorted(job_dir.glob("*/result.json")):
            result = read_json(result_path)
            task = result.get("task_name", "")
            agent = agent_name(result.get("config", {}).get("agent", {}))
            cell = (agent, task)
            if cell not in expected:
                continue
            benchmark = task.split("-", 1)[0]
            key = SCORE_KEYS[benchmark]
            # Harbor reads the reward before teardown. Files on disk can be rewritten by a
            # verifier that reached this trial's container through a reused port.
            rewards = (result.get("verifier_result") or {}).get("rewards") or {}
            details = read_json(result_path.parent / "verifier/details.json")
            if details and details.get("id") != task:
                contaminated.append({"job": job_dir.name, "trial": result_path.parent.name})
                continue
            score = rewards.get(key)
            if type(score) in (int, float) and score in (0, 1):
                scores.setdefault(cell, []).append(int(score))

        for (agent, task), count in sorted(expected.items()):
            benchmark = task.split("-", 1)[0]
            values = scores.get((agent, task), [])[:count]
            group = groups.setdefault(agent, {}).setdefault(
                benchmark, {"expected": 0, "scored": 0, "missing": 0, SCORE_KEYS[benchmark]: 0}
            )
            group["expected"] += count
            group["scored"] += len(values)
            group[SCORE_KEYS[benchmark]] += sum(values)
            group["missing"] += count - len(values)
            if len(values) < count:
                missing.append(
                    {
                        "job": job_dir.name,
                        "agent": agent,
                        "task": task,
                        "count": count - len(values),
                    }
                )

    cells = [cell for benchmarks in groups.values() for cell in benchmarks.values()]
    summary = {
        # The shared collector requires every expected cell to be scored.
        "expected_total": sum(cell["expected"] for cell in cells),
        "total": sum(cell["scored"] for cell in cells),
        "passed": sum(cell.get("reward", 0) for cell in cells),
        "errors": sum(cell["missing"] for cell in cells),
        "complete": bool(groups) and not missing and not missing_locks,
        "by_agent": groups,
        "missing": missing,
        "missing_locks": missing_locks,
        "contaminated": contaminated,
    }
    results = run_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(summarize(Path(sys.argv[1])))
