import math
import re
from collections import defaultdict

SNAPSHOTS = ("logs/vllm-metrics/start.prom", "logs/vllm-metrics/end.prom")
HISTOGRAMS = {
    "e2e": "e2e_request_latency_seconds",
    "queue": "request_queue_time_seconds",
    "prefill": "request_prefill_time_seconds",
    "decode": "request_decode_time_seconds",
    "ttft": "time_to_first_token_seconds",
    "inference": "request_inference_time_seconds",
}
METRICS = {
    "request_count": "request_success_total",
    "prompt_tokens": "prompt_tokens_total",
    "generation_tokens": "generation_tokens_total",
    "prefix_cache_hits": "prefix_cache_hits_total",
    "prefix_cache_queries": "prefix_cache_queries_total",
    **{
        f"{column}_seconds_{suffix}": f"{metric}_{suffix}"
        for column, metric in HISTOGRAMS.items()
        for suffix in ("sum", "count")
    },
}
SAMPLE = re.compile(rb"vllm:([a-z0-9_]+)(\{.*\})?\s+(\S+)(?:\s+\d+)?\s*")


def parse_snapshot(snapshot: bytes) -> dict[str, dict[bytes, float]]:
    families = defaultdict(dict)
    for line in snapshot.splitlines():
        if match := SAMPLE.fullmatch(line):
            name, labels, value = match.groups()
            try:
                number = float(value)
            except ValueError:
                continue
            if math.isfinite(number):
                families[name.decode()][labels or b""] = number
    return dict(families)


def metric_deltas(files: dict[str, bytes]) -> dict[str, float]:
    start = parse_snapshot(files.get("start.prom", b""))
    end = parse_snapshot(files.get("end.prom", b""))
    deltas = {}
    for column, metric in METRICS.items():
        before, after = start.get(metric), end.get(metric)
        if before is None or after is None or before.keys() - after.keys():
            continue
        values = [value - before.get(labels, 0) for labels, value in after.items()]
        if min(values) >= 0:
            deltas[column] = sum(values)
    return deltas


def summarize_metrics(snapshots: list[dict[str, float]]) -> dict[str, float | None]:
    return {
        name: sum(row[name] for row in snapshots) if all(name in row for row in snapshots) else None
        for name in METRICS
    }
