"""Compare the answers in Harbor archives with the gold in the frozen task plans.

Run with Python and NumPy. Pass one --plan per model or extra benchmark plan.
Pass --sacct a file from sacct -P -o JobIDRaw,ElapsedRaw,AllocTRES. If Slurm
time is absent, use the span of the GPU samples as a lower bound for job time.
Divide each job's cost among its archived trials in proportion to agent time.
Use the median trial time for attempts whose agent time is absent.

The CSV files distinguish paired items, items with a score, and planned items.
The "complete" scope includes only chunks that have all four methods on each
item. The "all" scope uses all available pairs. The confidence intervals describe
those pairs. Missing pairs can change the result.

For TeleQnA, option_accuracy reproduces the task verifier. The alternate
declared_option_accuracy uses every declared option ID. If the response has
no valid explicit option, the alternate accepts one numbered heading at
the start of the response whose leading words match the declared option.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sys
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path, PurePosixPath
from statistics import mean, median

import numpy as np

METHODS = {
    "ClosedBookAgent": "closed-book",
    "BasicRagAgent": "basic-rag",
    "TelcoRagAgent": "telco-rag",
    "DeepSpecsAgent": "deepspecs",
}
BASELINE = "closed-book"
GPUS = ("l40s", "a100")
VIEWS = {"mixed": GPUS, **{gpu: (gpu,) for gpu in GPUS}}
DRAWS = 10_000
SEED = 42
EQUIVALENCE_MARGIN = 0.02
ACCURACY = ("option_accuracy", "token_f1", "abstention_correct")
DECLARED_OPTION_ACCURACY = "declared_option_accuracy"
BINARY_METRICS = ("option_accuracy", DECLARED_OPTION_ACCURACY, "abstention_correct", "exact_match")
RANKING = ("recall@10", "mrr@10", "ndcg@10")
PAIRED_METRICS = (
    *ACCURACY,
    DECLARED_OPTION_ACCURACY,
    "exact_match",
    "answer_correctness",
    *RANKING,
)
MEMBERS = {
    ("result.json",),
    ("agent", "answer.json"),
    ("agent", "rag_trace.json"),
    ("verifier", "reward.json"),
    ("verifier", "details.json"),
}
TOKEN = re.compile(r"\d+(?:[.,]\d+)+|\w+")
ENTITY = re.compile(
    r"\b(?:\d{2}\.\d{3}(?:-\d+)*|T\d{4}|N[A-Z]{2}\d|N[a-z]{3,6}|[A-Z][A-Z0-9]{2,})\b"
)
ANSWER = re.compile(
    r"(?:^|[.!?]\s+)[\s*_#>`-]*answer(?:\s*:\s*|\s+)(?:option\s*)?\**\s*([0-9]+)\b",
    re.I | re.M,
)
OPTION_HEADING = re.compile(r"^\s*[#>*_`]*\s*([1-9]\d*)\s*[:)]\s*[*_`]*\s*(.+)$", re.M)
OPTION_TERMS = re.compile(r"\w+(?:[.,]\d+)*")
LAST = datetime.max.replace(tzinfo=UTC)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(data) -> bytes:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def timestamp(text: str | None) -> datetime | None:
    if text is None:
        return None
    parsed = datetime.fromisoformat(text.replace("/", "-"))
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


@dataclass
class Benchmark:
    chunks: list[list[str]]
    gold: dict[str, dict]
    metrics: tuple[str, ...]


def task_options(path: Path, expected: dict) -> dict[str, str]:
    _, start, contents = path.read_text().rpartition("```json\n")
    body, end, _ = contents.partition("\n```")
    if not start or not end:
        raise ValueError(f"The task instruction has no JSON block: {path}")
    task = json.loads(body)
    choices = {str(row["id"]): row["text"] for row in task["options"]}
    if (
        task["id"] != expected["id"]
        or len(choices) != len(task["options"])
        or str(expected["answer_id"]) not in choices
    ):
        raise ValueError(f"The task options do not match the gold: {path}")
    return choices


def read_plans(paths: list[Path], tasks: Path) -> tuple[dict, list]:
    benchmarks, provenance = {}, []
    for path in paths:
        plan = json.loads(path.read_bytes())
        sha = plan.pop("sha256")
        if plan["version"] != 1 or sha != digest(canonical(plan)):
            raise ValueError(f"The plan hash does not match {path}")
        model = plan["model"]
        record = {"model": model, "plan": str(path), "sha256": sha, "gold": {}}
        for name, entry in plan["benchmarks"].items():
            chunks = entry["chunks"]
            ids = [item for chunk in chunks for item in chunk]
            if len(set(ids)) != entry["tasks"] or len(ids) != entry["tasks"]:
                raise ValueError(f"The chunks of {name} do not cover the plan once in {path}")
            if (model, name) in benchmarks:
                raise ValueError(f"More than one plan contains {model} and {name}")
            gold = {}
            gold_digest = hashlib.sha256()
            options_digest = hashlib.sha256()
            known = set()
            for item in ids:
                task = tasks / name / item
                raw = (task / "tests/expected.json").read_bytes()
                expected = json.loads(raw)
                if expected["id"] != item or expected["benchmark"] != name:
                    raise ValueError(f"The gold ID does not match {name}/{item}")
                gold_digest.update(canonical(expected) + b"\n")
                gold[item] = expected
                if expected["kind"] == "mcq":
                    known.add("option_accuracy")
                    if name == "teleqna":
                        choices = task_options(task / "instruction.md", expected)
                        options_digest.update(canonical(choices) + b"\n")
                        expected["option_choices"] = choices
                        known.add(DECLARED_OPTION_ACCURACY)
                if expected.get("answerable") is False:
                    known.add("abstention_correct")
                if references(expected) and expected.get("answerable") is not False:
                    known.update(("token_f1", "exact_match"))
                if expected.get("qrels"):
                    known.update(RANKING)
            if not known.intersection(ACCURACY):
                known.add("answer_correctness")
            benchmarks[model, name] = Benchmark(
                chunks, gold, tuple(metric for metric in PAIRED_METRICS if metric in known)
            )
            record["gold"][name] = gold_digest.hexdigest()
            if DECLARED_OPTION_ACCURACY in known:
                record.setdefault("option_choices", {})[name] = options_digest.hexdigest()
        provenance.append(record)
    return benchmarks, provenance


def references(gold: dict) -> list[str]:
    return [ref for ref in gold.get("references", [gold.get("reference")]) if ref]


def explicit_option(text: str) -> str:
    lines = text.strip().splitlines()
    if not lines:
        return ""
    first = lines[0].lstrip("#> ").translate(str.maketrans("", "", "*_`")).strip()
    if match := re.fullmatch(r"answer\s+option\s+([0-9]+)[.!]?", first, re.I):
        candidate = match[1]
    elif matched := ANSWER.findall(lines[-1]):
        candidate = matched[-1]
    elif match := re.match(r"^\s*option\s+([0-9]+)\b", lines[-1], re.I):
        candidate = match[1]
    elif re.fullmatch(r"[0-9]+", text.strip()):
        candidate = text.strip()
    else:
        candidate = next(iter(reversed(ANSWER.findall(text.strip()))), "")
    return candidate.lstrip("0")


def option(text: str) -> int | None:
    return {"1": 1, "2": 2, "3": 3, "4": 4}.get(explicit_option(text))


def declared_option(text: str, choices: dict[str, str]) -> str | None:
    candidate = explicit_option(text)
    if candidate in choices:
        return candidate
    headings = list(OPTION_HEADING.finditer(text))
    if len(headings) != 1:
        return None
    heading = headings[0]
    number, option_text = heading.groups()
    if text[: heading.start()].strip() or number not in choices:
        return None
    expected = OPTION_TERMS.findall(choices[number].casefold())
    actual = OPTION_TERMS.findall(option_text.casefold())
    return number if expected and actual[: len(expected)] == expected else None


def lcs_length(answer: list[str], reference: list[str]) -> int:
    # Each bit marks an increase in the longest common subsequence at that position.
    positions: dict[str, int] = defaultdict(int)
    for index, token in enumerate(reference):
        positions[token] |= 1 << index
    row = 0
    for token in answer:
        present = row | positions[token]
        row = present & ~(present - ((row << 1) | 1))
    return row.bit_count()


def answer_scores(answer: str, gold: dict) -> dict[str, float]:
    scores = {}
    if gold["kind"] == "mcq":
        scores["option_accuracy"] = int(option(answer) == gold["answer_id"])
        if choices := gold.get("option_choices"):
            scores[DECLARED_OPTION_ACCURACY] = int(
                declared_option(answer, choices) == str(gold["answer_id"])
            )
    if gold.get("answerable") is False:
        return scores | {
            "abstention_correct": int(bool(re.fullmatch(r"abstain[.!]?", answer.strip(), re.I)))
        }
    if not (refs := references(gold)):
        return scores

    words = TOKEN.findall(answer.casefold())
    count = Counter(words)
    exact, f1, rouge = [], [], []
    for ref in refs:
        target = TOKEN.findall(ref.casefold())
        total = len(words) + len(target)
        exact.append(int(words == target))
        f1.append(2 * (count & Counter(target)).total() / total if total else 0)
        rouge.append(2 * lcs_length(words, target) / total if total else 0)
    scores.update(exact_match=max(exact), token_f1=max(f1), rouge_l=max(rouge))
    entities = {value.casefold() for ref in refs for value in ENTITY.findall(ref)}
    if entities:
        # Match the entity pattern before case folding. Some branches require upper case.
        found = {value.casefold() for value in ENTITY.findall(answer)}
        scores["entity_recall"] = len(entities & found) / len(entities)
    return scores


def retrieval_scores(docs: list[dict], gold: dict) -> dict[str, float]:
    rel = {key: int(grade) for key, grade in (gold.get("qrels") or {}).items() if grade > 0}
    if not rel:
        return {}
    hits = []
    seen = set()
    for doc in docs[:10]:
        key = str(doc.get("chunk_id", ""))
        hits.append(rel.get(key, 0) if key not in seen else 0)
        seen.add(key)
    best = sorted(rel.values(), reverse=True)

    def dcg(grades):
        return sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(grades, 1))

    scores = {}
    for k in (1, 3, 5, 10):
        positions = [rank for rank, grade in enumerate(hits[:k], 1) if grade]
        scores.update(
            {
                f"recall@{k}": len(positions) / len(rel),
                f"precision@{k}": len(positions) / k,
                f"hit_rate@{k}": int(bool(positions)),
                f"mrr@{k}": 1 / positions[0] if positions else 0,
                f"map@{k}": sum(i / rank for i, rank in enumerate(positions, 1)) / min(k, len(rel)),
                f"ndcg@{k}": dcg(hits[:k]) / dcg(best[:k]),
            }
        )
    return scores


def read_archive(path: Path) -> dict:
    trials = defaultdict(dict)
    with tarfile.open(path, "r|gz") as stream:
        for member in stream:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 4 or parts[0] != "logs" or ".." in parts:
                continue
            for suffix in (parts[-2:], parts[-1:]):
                if suffix in MEMBERS:
                    with stream.extractfile(member) as data:
                        trials[parts[: -len(suffix)]][suffix[-1]] = json.load(data)
                    break
    return trials


@dataclass
class Allocation:
    job: str
    gpu: str
    count: int
    verified: bool
    seconds: float | None
    cost_source: str
    sample_count: int
    compute_pct: float | None
    first_sample: datetime | None
    last_sample: datetime | None


def read_sacct(paths: list[Path]) -> dict[str, float]:
    elapsed = {}
    for path in paths:
        with path.open(newline="") as stream:
            rows = csv.DictReader(stream, delimiter="|")
            fields = ("JobIDRaw", "ElapsedRaw", "AllocTRES")
            if not set(fields).issubset(rows.fieldnames or ()):
                raise ValueError(f"{path} must have the sacct columns {', '.join(fields)}")
            for row in rows:
                if row["JobIDRaw"].isdecimal() and row["ElapsedRaw"].isdecimal():
                    total = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", row["AllocTRES"])
                    if total:
                        elapsed[row["JobIDRaw"]] = int(row["ElapsedRaw"]) * int(total[1])
    return elapsed


def read_allocations(archive: Path, sacct: dict[str, float]) -> list[Allocation]:
    controller = archive.parent / ".controller"
    records = []
    for path in sorted(controller.glob("hardware-*.json")):
        record = json.loads(path.read_bytes())
        names = {gpu["name"] for gpu in record["gpus"]}
        if len(names) != 1 or "job_id" not in record:
            continue
        name = names.pop()
        gpu = "a100" if "A100" in name else ("l40s" if "L40S" in name else name)
        job = str(record["job_id"])
        count = len(record["gpus"])
        csv_path = controller / f"gpu-samples-{path.stem.removeprefix('hardware-')}.csv"
        times, compute = [], []
        if csv_path.is_file():
            with csv_path.open(newline="") as stream:
                for sample in csv.DictReader(stream, skipinitialspace=True):
                    times.append(timestamp(sample["timestamp"].strip()))
                    value = sample["utilization.gpu [%]"].removesuffix("%").strip()
                    if value.isdecimal():
                        compute.append(int(value))
        first, last = (min(times), max(times)) if times else (None, None)
        span = (last - first).total_seconds() if first and last and last > first else None
        source = "sacct" if job in sacct else ("sample_window" if span else "")
        seconds = sacct.get(job, span * count if span else None)
        records.append(
            Allocation(
                job,
                gpu,
                count,
                record["verified"],
                seconds,
                source,
                len(compute),
                mean(compute) if compute else None,
                first,
                last,
            )
        )
    return records


def allocation_of(trials: list, records: list[Allocation]) -> Allocation | None:
    if len(records) == 1:
        return records[0]
    starts = [timestamp(trial["started_at"]) for trial in trials if trial.get("started_at")]
    # Bind a repeated campaign's archive only if the trial times identify one attempt.
    if starts:
        first = min(starts)
        candidates = [
            record
            for record in records
            if record.first_sample
            and record.last_sample
            and 0 <= (first - record.first_sample).total_seconds()
            and (first - record.last_sample).total_seconds() <= 35
        ]
        if len(candidates) == 1:
            return candidates[0]
    return None


@dataclass
class Trial:
    model: str
    benchmark: str
    item: str
    method: str
    run: str
    name: str
    end: datetime
    gpu: str
    metrics: dict[str, float]
    hashes: dict[str, str | None]
    gpu_seconds: float | None
    cost_source: str
    job: str

    @property
    def order(self) -> tuple:
        return (self.end, self.run, self.name)


@dataclass
class Evidence:
    trials: list[Trial] = field(default_factory=list)
    allocation_rows: list[dict] = field(default_factory=list)
    differences: list[dict] = field(default_factory=list)
    inputs: list[dict] = field(default_factory=list)
    excluded: Counter = field(default_factory=Counter)


def name_method(trial: dict) -> tuple[str | None, str | None]:
    agent = trial.get("config", {}).get("agent", {})
    method = (agent.get("import_path") or "").rpartition(":")[-1]
    return agent.get("model_name"), METHODS.get(method)


def execution_seconds(trial: dict) -> float | None:
    execution = trial.get("agent_execution") or trial
    start, end = timestamp(execution.get("started_at")), timestamp(execution.get("finished_at"))
    return (end - start).total_seconds() if start and end and end > start else None


def archives_for(output: Path, archive_list: Path | None):
    paths = (
        (output / entry for entry in archive_list.read_text().splitlines() if entry.strip())
        if archive_list
        else output.glob("*/evaluation/harbor-jobs.tar.gz")
    )
    return sorted(set(paths))


def scan(benchmarks, archives: Iterable[Path], sacct, evidence: Evidence, excluded_patterns):
    items = {
        (model, item): (name, gold)
        for (model, name), benchmark in benchmarks.items()
        for item, gold in benchmark.gold.items()
    }
    allowed_models = {model for model, _ in benchmarks}
    for path in archives:
        run = path.parent.parent.name
        if any(pattern in run for pattern in excluded_patterns):
            continue
        try:
            raw = read_archive(path)
            records = read_allocations(path, sacct)
        except (ValueError, OSError, EOFError, tarfile.TarError) as exc:
            evidence.inputs.append({"archive": str(path), "error": str(exc)})
            evidence.excluded["unreadable_archive"] += 1
            continue
        results = [files for files in raw.values() if "task_name" in files.get("result.json", {})]
        relevant = [
            files for files in results if name_method(files["result.json"])[0] in allowed_models
        ]
        if not relevant:
            continue
        alloc = allocation_of([files["result.json"] for files in relevant], records)
        weights = [execution_seconds(files["result.json"]) for files in results]
        durations = [weight for weight in weights if weight is not None]
        fallback = median(durations) if durations else 1
        weights = [w or fallback for w in weights]
        allocated = alloc.seconds if alloc else None
        per_weight = allocated / math.fsum(weights) if allocated is not None else None
        with path.open("rb") as stream:
            evidence.inputs.append(
                {
                    "archive": str(path),
                    "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                    "job": alloc.job if alloc else None,
                }
            )
        if alloc:
            evidence.allocation_rows.append(
                {
                    "run": run,
                    "job": alloc.job,
                    "gpu": alloc.gpu,
                    "gpu_count": alloc.count,
                    "verified": alloc.verified,
                    "gpu_seconds": alloc.seconds,
                    "source": alloc.cost_source,
                    "trials": len(results),
                    "trials_without_time": len(results) - len(durations),
                    "samples": alloc.sample_count,
                    "sample_mean_gpu_use_pct": alloc.compute_pct,
                }
            )
        for files, weight in zip(results, weights, strict=True):
            trial = files["result.json"]
            model, method = name_method(trial)
            item = trial["task_name"]
            match = items.get((model, item))
            if not match or method is None:
                evidence.excluded["outside_plan_or_method"] += 1
                continue
            if not alloc or alloc.gpu not in GPUS:
                evidence.excluded["gpu_unknown_or_outside_view"] += 1
                continue
            if alloc.verified is not True:
                evidence.excluded["unverified_hardware"] += 1
                continue
            name, gold = match
            if "reward.json" not in files:
                evidence.excluded["missing_reward"] += 1
                continue
            details = files.get("details.json", {})
            if details.get("id", item) != item or details.get("benchmark", name) != name:
                raise ValueError(f"The verifier ID does not match {run}/{trial['trial_name']}")
            answer = files.get("answer.json", {}).get("text") or ""
            trace = files.get("rag_trace.json")
            scores = answer_scores(answer, gold)
            if trace is not None:
                scores |= retrieval_scores(trace["docs"], gold)
            previous = details.get("metrics", {})
            archived_metrics = (scores.keys() | (previous.keys() & set(PAIRED_METRICS))) - {
                DECLARED_OPTION_ACCURACY
            }
            for metric in archived_metrics:
                expected, observed = scores.get(metric), previous.get(metric)
                equal = (
                    expected == observed
                    if None in (expected, observed)
                    else math.isclose(expected, observed, rel_tol=0, abs_tol=1e-12)
                )
                if not equal:
                    evidence.differences.append(
                        {
                            "model": model,
                            "benchmark": name,
                            "item": item,
                            "method": method,
                            "run": run,
                            "trial": trial["trial_name"],
                            "metric": metric,
                            "recomputed": expected,
                            "archived": observed,
                        }
                    )
            if (
                "option_accuracy" in scores
                and files["reward.json"].get("reward") != scores["option_accuracy"]
            ):
                evidence.differences.append(
                    {
                        "model": model,
                        "benchmark": name,
                        "item": item,
                        "method": method,
                        "run": run,
                        "trial": trial["trial_name"],
                        "metric": "reward",
                        "recomputed": scores["option_accuracy"],
                        "archived": files["reward.json"].get("reward"),
                    }
                )
            fingerprints = trace or {}
            evidence.trials.append(
                Trial(
                    model,
                    name,
                    item,
                    method,
                    run,
                    trial["trial_name"],
                    timestamp(trial.get("finished_at")) or LAST,
                    alloc.gpu,
                    scores,
                    {
                        "answer_sha256": digest(answer.encode()),
                        **{
                            key: fingerprints.get(key)
                            for key in ("snapshot_sha256", "template_sha256", "final_prompt_sha256")
                        },
                    },
                    weight * per_weight if per_weight is not None else None,
                    alloc.cost_source,
                    alloc.job,
                )
            )


def bootstrap(delta: list[float]) -> tuple[float | None, float | None]:
    if len(delta) < 2:
        return None, None
    rng = np.random.default_rng(SEED)
    counts = Counter(delta)
    if len(counts) <= 8:
        support, frequency = zip(*counts.items(), strict=True)
        samples = rng.multinomial(len(delta), np.array(frequency) / len(delta), size=DRAWS)
        means = samples @ np.array(support) / len(delta)
    else:
        values = np.array(delta)
        means = np.concatenate(
            [
                values[rng.integers(len(delta), size=(min(128, DRAWS - draw), len(delta)))].mean(1)
                for draw in range(0, DRAWS, 128)
            ]
        )
    return tuple(float(value) for value in np.quantile(means, (0.025, 0.975)))


def exact_sign(wins: int, losses: int) -> tuple[float, float]:
    # Sum the binomial tail from its largest term. Keep the log when p underflows.
    n, k = wins + losses, min(wins, losses)
    if not n:
        return 1.0, 0.0
    term = tail = 1.0
    for count in range(k, 0, -1):
        term *= count / (n - count + 1)
        tail += term
    log_p = min(
        0.0,
        math.log(2 * tail)
        + math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        - n * math.log(2),
    )
    return math.exp(log_p), log_p / math.log(10)


def comparison(delta: list[float], binary=False) -> dict:
    lower, upper = bootstrap(delta)
    wins = sum(value > 0 for value in delta)
    losses = sum(value < 0 for value in delta)
    p, log_p = exact_sign(wins, losses) if delta else (None, None)
    return {
        "paired_n": len(delta),
        "difference": mean(delta) if delta else None,
        "ci95_low": lower,
        "ci95_high": upper,
        "wins": wins,
        "losses": losses,
        "ties": len(delta) - wins - losses,
        "test": "exact McNemar" if binary else "exact sign",
        "p_two_sided": p,
        "log10_p_two_sided": log_p,
    }


def sample_rows(trials: list[Trial]) -> dict:
    first = {}
    for row in sorted(trials, key=lambda trial: trial.order):
        by_gpu = first.setdefault((row.model, row.benchmark, row.item, row.method), {})
        by_gpu.setdefault(row.gpu, row)
    return first


def selected_rows(first: dict, gpus: tuple[str, ...]) -> dict:
    selected = defaultdict(dict)
    for (model, name, item, method), by_gpu in first.items():
        available = [by_gpu[gpu] for gpu in gpus if gpu in by_gpu]
        if available:
            selected[model, name][item, method] = min(available, key=lambda row: row.order)
    return selected


def write_csv(path: Path, data: list[dict], fields: Iterable[str] | None = None):
    if fields is None:
        fields = dict.fromkeys(key for row in data for key in row)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "xt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def score_rows(benchmark: Benchmark, rows: dict, view: str) -> tuple[list, list, list, dict]:
    methods = list(METHODS.values())
    chunk_stats, complete = [], set()
    for wave, chunk in enumerate(benchmark.chunks, 1):
        counts = Counter(method for item in chunk for method in methods if (item, method) in rows)
        matched = [item for item in chunk if all((item, method) in rows for method in methods)]
        if len(matched) == len(chunk):
            complete.update(chunk)
        chunk_stats.append(
            {
                "wave": wave,
                "planned_items": len(chunk),
                "complete_items": len(matched),
                "missing_pairs": len(chunk) * len(methods) - counts.total(),
                **{f"{method}_scored": counts[method] for method in methods},
            }
        )
    planned = len(benchmark.gold)
    scores, cost = [], []
    effects = {}
    for scope, items in (("all", benchmark.gold), ("complete", dict.fromkeys(sorted(complete)))):
        available = {method: {} for method in methods}
        for (item, method), row in rows.items():
            if item in items:
                available[method][item] = row
        for method, trials in available.items():
            metrics = defaultdict(dict)
            for item, trial in trials.items():
                for metric, value in trial.metrics.items():
                    metrics[metric][item] = value
            for metric in sorted(set(metrics) | set(benchmark.metrics)):
                values = metrics[metric]
                stats = {
                    "scope": scope,
                    "method": method,
                    "metric": metric,
                    "planned_items": planned,
                    "scored_items": len(trials),
                    "n": len(values),
                    "coverage": len(values) / planned,
                    "score": mean(values.values()) if values else None,
                }
                base = available[BASELINE]
                if method != BASELINE and metric in PAIRED_METRICS:
                    paired = sorted(
                        item for item in values if item in base and metric in base[item].metrics
                    )
                    deltas = {item: values[item] - base[item].metrics[metric] for item in paired}
                    stats |= (
                        {
                            "paired_score": mean(values[item] for item in paired),
                            "closed_book_paired_score": mean(
                                base[item].metrics[metric] for item in paired
                            ),
                        }
                        if paired
                        else {"paired_score": None, "closed_book_paired_score": None}
                    )
                    stats.update(
                        paired_coverage=len(paired) / planned,
                        **comparison(
                            list(deltas.values()),
                            binary=metric in BINARY_METRICS,
                        ),
                    )
                    if scope == "all":
                        effects[method, metric] = deltas
                scores.append(stats)
            for gpu in VIEWS[view]:
                used = [trial for trial in trials.values() if trial.gpu == gpu]
                for source in ("sacct", "sample_window", ""):
                    measured = [trial for trial in used if trial.cost_source == source]
                    if not measured:
                        continue
                    seconds = [
                        trial.gpu_seconds for trial in measured if trial.gpu_seconds is not None
                    ]
                    cost.append(
                        {
                            "scope": scope,
                            "method": method,
                            "gpu": gpu,
                            "source": source or "unknown",
                            "planned_items": planned,
                            "scored_items_on_gpu": len(used),
                            "timed_items": len(seconds),
                            "jobs": len({trial.job for trial in measured}),
                            "gpu_seconds_per_item": mean(seconds) if seconds else None,
                        }
                    )
    return scores, chunk_stats, cost, effects


def hardware_rows(first: dict, benchmarks: dict) -> tuple[list, list]:
    grouped = defaultdict(list)
    items = []
    for (model, name, item, method), gpus in sorted(first.items()):
        if set(gpus) != set(GPUS):
            continue
        l40s, a100 = (gpus[gpu] for gpu in GPUS)
        shared = a100.metrics.keys() & l40s.metrics.keys() & set(PAIRED_METRICS)
        same_setup = all(
            a100.hashes[key] is not None and a100.hashes[key] == l40s.hashes[key]
            for key in ("snapshot_sha256", "template_sha256")
        )
        same_prompt = a100.hashes["final_prompt_sha256"] is not None and (
            a100.hashes["final_prompt_sha256"] == l40s.hashes["final_prompt_sha256"]
        )
        same_answer = a100.hashes["answer_sha256"] == l40s.hashes["answer_sha256"]
        common = {
            "model": model,
            "benchmark": name,
            "item": item,
            "method": method,
            "l40s_run": l40s.run,
            "l40s_trial": l40s.name,
            "a100_run": a100.run,
            "a100_trial": a100.name,
            "l40s_first": l40s.order < a100.order,
            "same_setup": same_setup,
            "same_prompt": same_prompt,
            "same_answer": same_answer,
        }
        items.append({**common, "metric": "answer_text", "equal": same_answer})
        metrics = [
            (metric, a100.metrics[metric], l40s.metrics[metric]) for metric in sorted(shared)
        ]
        for metric, high, low in metrics:
            items.append(
                {
                    **common,
                    "metric": metric,
                    "l40s_score": low,
                    "a100_score": high,
                    "equal": low == high,
                }
            )
        for scope, keep in (
            ("overlap", True),
            ("l40s_first", common["l40s_first"]),
            ("same_setup", same_setup),
            ("same_prompt", same_setup and same_prompt),
        ):
            if keep:
                grouped[model, name, method, scope, "answer_text"].append(int(same_answer))
                for metric, high, low in metrics:
                    grouped[model, name, method, scope, metric].append(high - low)
    report = []
    for (model, name, method, scope, metric), values in sorted(grouped.items()):
        details = {
            "model": model,
            "benchmark": name,
            "method": method,
            "scope": scope,
            "metric": metric,
            "n": len(values),
            "planned_items": len(benchmarks[model, name].gold),
        }
        if metric == "answer_text":
            low, high = bootstrap(values)
            details.update(agreement=mean(values), agreement_ci95_low=low, agreement_ci95_high=high)
        else:
            low, high = bootstrap([int(value == 0) for value in values])
            details.update(
                agreement=values.count(0) / len(values),
                agreement_ci95_low=low,
                agreement_ci95_high=high,
                **comparison(
                    values,
                    binary=metric in BINARY_METRICS,
                ),
            )
            lo, hi = details["ci95_low"], details["ci95_high"]
            details["within_margin"] = (
                None if lo is None else -EQUIVALENCE_MARGIN < lo <= hi < EQUIVALENCE_MARGIN
            )
        report.append(details)
    return report, items


def cross_sizes(effects: dict, benchmarks: dict) -> list[dict]:
    rows = []
    by_benchmark = defaultdict(list)
    for model, name in benchmarks:
        by_benchmark[name].append(model)
    for name, models in by_benchmark.items():
        adjacent = list(pairwise(models))
        from_first = [(models[0], model) for model in models[2:]]
        for prior, next_model in adjacent + from_first:
            planned = len(
                benchmarks[prior, name].gold.keys() & benchmarks[next_model, name].gold.keys()
            )
            for method in (value for value in METHODS.values() if value != BASELINE):
                left = effects[prior, name]
                right = effects[next_model, name]
                for metric in sorted(
                    key[1] for key in left.keys() & right.keys() if key[0] == method
                ):
                    a, b = left[method, metric], right[method, metric]
                    common = sorted(a.keys() & b.keys())
                    rows.append(
                        {
                            "benchmark": name,
                            "model": next_model,
                            "prior_model": prior,
                            "method": method,
                            "metric": metric,
                            "planned_items": planned,
                            "paired_coverage": len(common) / planned if planned else None,
                            "prior_gain": mean(a[item] for item in common) if common else None,
                            "model_gain": mean(b[item] for item in common) if common else None,
                            **comparison([b[item] - a[item] for item in common]),
                        }
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        action="append",
        required=True,
        help="Frozen plan path. Give plans in model size order.",
    )
    parser.add_argument("--tasks", type=Path, required=True, help="Folder with the task tests.")
    parser.add_argument("--output", type=Path, required=True, help="Folder with the Harbor runs.")
    parser.add_argument("--out", type=Path, required=True, help="New folder for the report.")
    parser.add_argument("--archive-list", type=Path, help="Run archive paths relative to --output.")
    parser.add_argument("--sacct", type=Path, action="append", default=[])
    parser.add_argument(
        "--view",
        choices=VIEWS,
        default="mixed",
        help="Source of scores. Hardware comparison uses both GPUs in every view.",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=["smoke", "judge"],
        help="Exclude runs whose name contains this text.",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Use a new report folder. {args.out} already exists.")
    benchmarks, plans = read_plans(args.plan, args.tasks)
    evidence = Evidence()
    scan(
        benchmarks,
        archives_for(args.output, args.archive_list),
        read_sacct(args.sacct),
        evidence,
        args.exclude,
    )
    first = sample_rows(evidence.trials)
    selected = selected_rows(first, VIEWS[args.view])
    scores, coverage, cost, effects = [], [], [], {}
    item_rows = []
    for (model, name), benchmark in benchmarks.items():
        fields = {"model": model, "benchmark": name, "view": args.view}
        rows = selected[model, name]
        summary, chunks, timing, gains = score_rows(benchmark, rows, args.view)
        complete = {
            item
            for row in chunks
            if row["missing_pairs"] == 0
            for item in benchmark.chunks[row["wave"] - 1]
        }
        scores.extend(fields | row for row in summary)
        coverage.extend(fields | row for row in chunks)
        cost.extend(fields | row for row in timing)
        item_rows.extend(
            fields
            | {
                "item": item,
                "method": method,
                "run": trial.run,
                "trial": trial.name,
                "gpu": trial.gpu,
                "complete_chunk": item in complete,
                **trial.metrics,
            }
            for (item, method), trial in sorted(rows.items())
        )
        effects[model, name] = gains
    hardware, hardware_items = hardware_rows(first, benchmarks)
    args.out.mkdir(parents=True)
    for filename, data in (
        ("scores.csv", scores),
        ("coverage.csv", coverage),
        ("cost.csv", cost),
        ("allocations.csv", evidence.allocation_rows),
        ("items.csv.gz", item_rows),
        ("archive-disagreements.csv", evidence.differences),
        ("hardware.csv", hardware),
        ("hardware-items.csv.gz", hardware_items),
        ("cross-size.csv", cross_sizes(effects, benchmarks)),
    ):
        write_csv(args.out / filename, data)
    (args.out / "inputs.json").write_text(
        json.dumps(
            {
                "plans": plans,
                "view": args.view,
                "excluded_run_text": args.exclude,
                "seed": SEED,
                "bootstrap_draws": DRAWS,
                "hardware_margin": EQUIVALENCE_MARGIN,
                "excluded_trials": evidence.excluded,
                "scanned_archives": evidence.inputs,
                "sacct": {str(path): digest(path.read_bytes()) for path in args.sacct},
            },
            indent=2,
        )
        + "\n"
    )
    if evidence.excluded["unreadable_archive"]:
        print("Some archives could not be read. See inputs.json.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
