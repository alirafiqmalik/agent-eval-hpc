import asyncio
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from weakref import WeakKeyDictionary

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories.agent import Agent
from harbor.models.trajectories.metrics import Metrics
from harbor.models.trajectories.step import Step
from harbor.models.trajectories.trajectory import Trajectory

from .embedder import QwenEmbedder
from .index import SearchIndex, index_path
from .llm import Call, ChatClient
from .pipeline import DEVIATIONS, Config, Retrieval, Router, Trace, run_pipeline
from .prompts import Option, Question

JSON_FENCE = re.compile(r"^ *```json[ \t]*\r?\n(.*?)^ *```[ \t]*$", re.DOTALL | re.MULTILINE)
_INIT_LOCKS: WeakKeyDictionary = WeakKeyDictionary()
_RETRIEVAL: dict[Path, Retrieval] = {}
_ROUTERS: dict[tuple[Path, Path], Router] = {}


def parse_instruction(instruction: str) -> Question:
    block = JSON_FENCE.search(instruction.replace("\r\n", "\n"))
    if block is None:
        raise ValueError("Expected a fenced JSON task in the Harbor instruction")
    item = json.loads(block[1])
    kind = item["kind"]
    if kind not in {"mcq", "open"}:
        raise ValueError(f"Unsupported Telecom QA kind {kind!r}")
    options = tuple(Option(**option) for option in item["options"] or [])
    return Question(item["id"], kind, item["question"], options)


def _load_retrieval(root: Path) -> Retrieval:
    embedder = QwenEmbedder()
    index = SearchIndex(index_path(root), embedder.device)
    return Retrieval(embedder, index)


async def _get_retrieval(config: Config, use_router: bool) -> tuple[Retrieval, Router | None]:
    loop = asyncio.get_running_loop()
    lock = _INIT_LOCKS.setdefault(loop, asyncio.Lock())
    root = (Path(os.environ["EVAL_DATA_ROOT"]) / "telecom-qa").resolve()
    resource_key = (root, Path(config.resources_dir).resolve())
    async with lock:
        if root not in _RETRIEVAL:
            _RETRIEVAL[root] = await asyncio.to_thread(_load_retrieval, root)
        retrieval = _RETRIEVAL[root]
        if not use_router:
            return retrieval, None
        if resource_key not in _ROUTERS:
            _ROUTERS[resource_key] = await asyncio.to_thread(Router, retrieval, resource_key[1])
        return retrieval, _ROUTERS[resource_key]


class _TelecomAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True)

    def __init__(
        self,
        *args,
        resources_dir=None,
        top_k=None,
        max_tokens_rephrase=None,
        max_tokens_candidates=None,
        max_tokens_final=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        overrides = {
            "resources_dir": resources_dir,
            "top_k": top_k,
            "max_tokens_rephrase": max_tokens_rephrase,
            "max_tokens_candidates": max_tokens_candidates,
            "max_tokens_final": max_tokens_final,
        }
        self.config = Config(
            **{key: value for key, value in overrides.items() if value is not None}
        )

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        item = parse_instruction(instruction)
        trace = Trace()
        calls: list[Call] = []
        retrieval = router = None
        answer = None
        client = ChatClient(
            self._get_env("OPENAI_BASE_URL") or os.environ["OPENAI_BASE_URL"],
            self._get_env("OPENAI_API_KEY") or os.environ["OPENAI_API_KEY"],
        )
        try:
            await client.discover_model()
            if self.name() != "closed-book":
                retrieval, router = await _get_retrieval(self.config, self.name() == "telco-rag")
            answer = await run_pipeline(item, client, self.config, trace, calls, retrieval, router)
        finally:
            await client.http.aclose()
            context.metadata = {
                "condition": self.name(),
                "served_model": client.model,
                "deviations": DEVIATIONS,
                "call_count": len(calls),
            }
            context.n_input_tokens = _usage_total([call.prompt_tokens for call in calls])
            context.n_output_tokens = _usage_total([call.completion_tokens for call in calls])
            context.n_cache_tokens = _usage_total([call.cached_tokens for call in calls])
            await asyncio.to_thread(self._write_logs, client.model, trace, calls, answer)

    def _write_logs(self, model: str | None, trace: Trace, calls: list[Call], answer: str | None):
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "rag_trace.json").write_text(json.dumps(asdict(trace), indent=2))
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
                session_id=self.session_id,
                agent=Agent(
                    name=self.name(),
                    version=self.version(),
                    model_name=model,
                ),
                steps=steps,
            )
            (self.logs_dir / "trajectory.json").write_text(
                trajectory.model_dump_json(indent=2, exclude_none=True)
            )
        if answer is not None:
            (self.logs_dir / "answer.json").write_text(json.dumps({"text": answer}))


def _usage_total(values: list[int | None]) -> int | None:
    return (
        sum(value for value in values if value is not None)
        if values and None not in values
        else None
    )


class ClosedBookAgent(_TelecomAgent):
    @staticmethod
    def name() -> str:
        return "closed-book"


class BasicRagAgent(_TelecomAgent):
    @staticmethod
    def name() -> str:
        return "basic-rag"


class TelcoRagAgent(_TelecomAgent):
    @staticmethod
    def name() -> str:
        return "telco-rag"
