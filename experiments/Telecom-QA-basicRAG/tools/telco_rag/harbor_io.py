import json
import re

from harbor.agents.base import BaseAgent
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories.agent import Agent
from harbor.models.trajectories.metrics import Metrics
from harbor.models.trajectories.step import Step
from harbor.models.trajectories.trajectory import Trajectory

from .llm import Call

JSON_FENCE = re.compile(r"^ *```json[ \t]*\r?\n(.*?)^ *```[ \t]*$", re.DOTALL | re.MULTILINE)


def read_instruction(instruction: str) -> dict:
    block = JSON_FENCE.search(instruction.replace("\r\n", "\n"))
    if block is None:
        raise ValueError("Expected a fenced JSON task in the Harbor instruction")
    return json.loads(block[1])


def write_trajectory(agent: BaseAgent, model: str | None, calls: list[Call]) -> None:
    if calls:
        steps = [
            Step(
                step_id=number,
                source="agent",
                model_name=model,
                message=call.text,
                llm_call_count=1,
                metrics=Metrics(
                    prompt_tokens=call.prompt_tokens,
                    completion_tokens=call.completion_tokens,
                    cached_tokens=call.cached_tokens,
                ),
                extra={
                    "kind": call.kind,
                    "e2e_seconds": call.e2e_seconds,
                    "ttft_seconds": call.ttft_seconds,
                    "finish_reason": call.finish_reason,
                    "sampling": call.sampling,
                },
            )
            for number, call in enumerate(calls, 1)
        ]
        trajectory = Trajectory(
            session_id=agent.session_id,
            agent=Agent(
                name=agent.name(),
                version=agent.version(),
                model_name=model,
            ),
            steps=steps,
        )
        (agent.logs_dir / "trajectory.json").write_text(
            trajectory.model_dump_json(indent=2, exclude_none=True)
        )


def record_usage(context: AgentContext, calls: list[Call]) -> None:
    context.n_input_tokens = _usage_total([call.prompt_tokens for call in calls])
    context.n_output_tokens = _usage_total([call.completion_tokens for call in calls])
    context.n_cache_tokens = _usage_total([call.cached_tokens for call in calls])


def _usage_total(values: list[int | None]) -> int | None:
    return (
        sum(value for value in values if value is not None)
        if values and None not in values
        else None
    )
