from dataclasses import dataclass, field
from typing import Literal

type Scalar = str | int | float | bool | None
type System = tuple[Scalar, ...]

PHASES = ("environment_setup", "agent_setup", "agent_execution", "verifier", "total")


@dataclass
class TrialRow:
    trial_key: str
    run_dir: str
    job_name: str
    trial_name: str
    task_name: str
    agent: str | None
    model: str | None
    dataset: str | None
    item: str
    attempt: int | None
    rewards: dict[str, float]
    score: float | None
    scored: bool
    exception_type: str | None
    environment_setup_s: float | None
    agent_setup_s: float | None
    agent_execution_s: float | None
    verifier_s: float | None
    total_s: float | None
    started_at: str | None
    finished_at: str | None
    input_tokens: int | None
    output_tokens: int | None
    cache_tokens: int | None
    n_steps: int | None
    n_llm_calls: int | None
    cost_usd: float | None
    extras: dict[str, Scalar]


@dataclass
class CallRow:
    trial_key: str
    step_id: int | None
    model: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    reasoning_tokens: int | None
    latency_s: float | None
    ttft_s: float | None
    kind: str | None
    finish_reason: str | None


@dataclass
class GpuSample:
    allocation_id: str
    time: str
    gpu_index: int
    util_pct: float | None
    memory_mib: float | None
    power_w: float | None


@dataclass
class Allocation:
    allocation_id: str
    run_dir: str
    job_id: str | None
    attempt: int | None
    node: str | None
    gpu_count: int | None
    verified: bool | None
    gpu_name: str | None = None
    gpu_memory_mb: int | None = None


@dataclass
class PairOutcome:
    item: str
    system_a: str
    system_b: str
    outcome: Literal["a", "b", "tie"]


@dataclass
class Collection:
    trials: list[TrialRow] = field(default_factory=list)
    calls: list[CallRow] = field(default_factory=list)
    gpu_samples: list[GpuSample] = field(default_factory=list)
    vllm_metrics: list[dict[str, str | float | None]] = field(default_factory=list)
    allocations: list[Allocation] = field(default_factory=list)
    job_results: int = 0
    malformed_results: int = 0
