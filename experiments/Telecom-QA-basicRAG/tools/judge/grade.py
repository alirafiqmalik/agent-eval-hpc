"""Check judgment coverage and attach the verifier-only system mapping."""

import argparse
import json
from collections import Counter
from pathlib import Path


def read_judgments(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def entries(judgments, key):
    rows = judgments.get(key)
    return (row for row in rows if isinstance(row, dict)) if isinstance(rows, list) else ()


def grade(judgments, expected):
    pair_slots = {(a, b, order): None for a, b in expected["comparisons"] for order in ("ab", "ba")}
    point_slots = dict.fromkeys(expected["pointwise"])
    seen = Counter()
    for row in entries(judgments, "pairs"):
        slot = tuple(row.get(key) for key in ("a", "b", "order"))
        if all(isinstance(field, str) for field in slot) and slot in pair_slots:
            seen[slot] += 1
            verdict = row.get("verdict")
            pair_slots[slot] = verdict if seen[slot] == 1 and verdict in ("A", "B") else None
    scored = (
        entries(judgments, "pointwise")
        if judgments.get("rubric_sha256") == expected.get("rubric_sha256")
        else ()
    )
    for row in scored:
        label, score = row.get("label"), row.get("score")
        if isinstance(label, str) and label in point_slots:
            seen[label] += 1
            valid = type(score) in (int, float) and 0 <= score <= 5
            point_slots[label] = score if seen[label] == 1 and valid else None

    pairs = [dict(a=a, b=b, order=order, verdict=v) for (a, b, order), v in pair_slots.items()]
    pointwise = [dict(label=label, score=score) for label, score in point_slots.items()]
    values = [*pair_slots.values(), *point_slots.values()]
    reward = sum(value is not None for value in values) / len(values) if values else 0.0
    return reward, expected | {"pairs": pairs, "scores": pointwise, "kind": "judge"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("/logs"))
    parser.add_argument("--tests", type=Path, default=Path("/tests"))
    args = parser.parse_args()
    expected = json.loads((args.tests / "expected.json").read_text(encoding="utf-8"))
    reward, details = grade(read_judgments(args.logs / "agent/judgments.json"), expected)
    output = args.logs / "verifier"
    output.mkdir(parents=True, exist_ok=True)
    for filename, value in (("details.json", details), ("reward.json", {"reward": reward})):
        (output / filename).write_text(json.dumps(value) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
