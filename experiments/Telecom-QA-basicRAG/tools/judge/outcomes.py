"""Export DeepSpecs judge outcomes for agentic-eval report."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from agentic_eval.analysis.collect import iter_run_trials

REVERSE = {"a": "b", "b": "a", "tie": "tie"}


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def record_rate(matchups, system, opponent):
    a, b = sorted((system, opponent))
    counts = matchups.get((a, b), {})
    wins = counts.get("a" if system == a else "b", 0)
    losses = counts.get("b" if system == a else "a", 0)
    ties = counts.get("tie", 0)
    n = wins + ties + losses
    return dict(
        opponent=opponent,
        wins=wins,
        ties=ties,
        losses=losses,
        win_rate=(wins + 0.5 * ties) / n if n else None,
    )


def judged_details(runs):
    """Yield each judge trial's details from unpacked logs or fetched archives."""
    for run in runs:
        for path, files in iter_run_trials(run):
            if "verifier/details.json" in files:
                yield path, json.loads(files["verifier/details.json"])


def export(runs, out):
    if isinstance(runs, Path):
        runs = [runs]
    pairs, points = [], []
    matchups = defaultdict(Counter)
    positions = defaultdict(Counter)
    consistency = Counter()
    failures = Counter(pairwise=0, pointwise=0)
    seen = set()
    systems = set()
    rubric_protocols = set()
    scores_by_system = defaultdict(list)
    anchor = None
    for path, details in judged_details(runs):
        if details.get("benchmark") != "deepspecs-judge":
            continue
        item = details["id"]
        if item in seen:
            raise ValueError(f"Multiple judge trials for {item} (at {path})")
        seen.add(item)
        rubric_protocols.add("rubric_sha256" in details)
        if anchor is not None and details["anchor"] != anchor:
            raise ValueError(f"Mixed judge anchors (at {path})")
        anchor = details["anchor"]
        mapping = details["systems"]
        systems.update(mapping.values())
        verdicts = {(row["a"], row["b"], row["order"]): row["verdict"] for row in details["pairs"]}
        for a, b in details["comparisons"]:
            ab, ba = (verdicts.get((a, b, order)) for order in ("ab", "ba"))
            failures["pairwise"] += (ab is None) + (ba is None)
            if ab is None or ba is None:
                status, winner = "unparsed", "tie"
            elif ab == ba:
                status, winner = "inconsistent", "tie"
            else:
                status, winner = "consistent", ab.lower()
            system_a, system_b = mapping[a], mapping[b]
            pairs.append(
                dict(
                    item=item,
                    system_a=system_a,
                    system_b=system_b,
                    winner=winner,
                    position_consistent=None if status == "unparsed" else status == "consistent",
                )
            )
            key = tuple(sorted((system_a, system_b)))
            positions[key][status] += 1
            consistency[status] += 1
            if status != "unparsed":
                matchups[key][winner if system_a == key[0] else REVERSE[winner]] += 1

        for row in details["scores"]:
            score = row["score"]
            if score is None:
                failures["pointwise"] += 1
            else:
                system = mapping[row["label"]]
                points.append(dict(item=item, system=system, score=score))
                scores_by_system[system].append(score)

    if not seen:
        raise ValueError(f"No graded DeepSpecs judge trials under {[str(run) for run in runs]}")
    if len(rubric_protocols) != 1:
        raise ValueError("Mixed question-specific rubrics and reference-only scoring")

    summary = dict(
        anchor=anchor,
        items=len(seen),
        pointwise_protocol="question_specific_rubric" if True in rubric_protocols else "reference",
        parse_failures=dict(failures),
        **position_summary(consistency),
        position_by_matchup=[
            dict(system_a=a, system_b=b, **position_summary(counts))
            for (a, b), counts in sorted(positions.items())
        ],
        systems={
            system: {
                "vs_anchor": record_rate(matchups, system, anchor),
                "vs_closed_book": record_rate(
                    matchups, system, f"{system.rsplit('|', 1)[0]}|closed-book"
                ),
                "pointwise_count": len(scores_by_system[system]),
                "pointwise_mean": (
                    sum(scores_by_system[system]) / len(scores_by_system[system])
                    if scores_by_system[system]
                    else None
                ),
            }
            for system in sorted(systems)
        },
    )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(
        out / "pairs.csv",
        ("item", "system_a", "system_b", "winner", "position_consistent"),
        sorted(pairs, key=lambda row: (row["item"], row["system_a"], row["system_b"])),
    )
    write_csv(
        out / "pointwise.csv",
        ("item", "system", "score"),
        sorted(points, key=lambda row: (row["item"], row["system"])),
    )
    (out / "judge-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def position_summary(counts):
    parsed = counts["consistent"] + counts["inconsistent"]
    return dict(
        consistent=counts["consistent"],
        inconsistent=counts["inconsistent"],
        unparsed=counts["unparsed"],
        position_consistency_rate=counts["consistent"] / parsed if parsed else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judge_run_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.judge_run_dirs, args.out)


if __name__ == "__main__":
    main()
