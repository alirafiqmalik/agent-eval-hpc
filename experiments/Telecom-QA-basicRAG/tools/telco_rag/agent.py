import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path
from weakref import WeakKeyDictionary

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .embedder import QwenEmbedder
from .harbor_io import read_instruction, record_usage, write_trajectory
from .index import SearchIndex, index_path
from .llm import Call, ChatClient
from .pipeline import DEVIATIONS, Config, Retrieval, Router, Trace, run_pipeline
from .prompts import Option, Question

_INIT_LOCKS: WeakKeyDictionary = WeakKeyDictionary()
_RETRIEVAL: dict[Path, Retrieval] = {}
_ROUTERS: dict[tuple[Path, Path], Router] = {}


def parse_instruction(instruction: str) -> Question:
    item = read_instruction(instruction)
    kind = item["kind"]
    if kind not in {"mcq", "open"}:
        raise ValueError(f"Unsupported Telecom QA kind {kind!r}")
    choices = item["options"] if kind == "mcq" else item.get("options")
    options = tuple(Option(**option) for option in choices or [])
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
            record_usage(context, calls)
            await asyncio.to_thread(self._write_logs, client.model, trace, calls, answer)

    def _write_logs(self, model: str | None, trace: Trace, calls: list[Call], answer: str | None):
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "rag_trace.json").write_text(json.dumps(asdict(trace), indent=2))
        write_trajectory(self, model, calls)
        if answer is not None:
            (self.logs_dir / "answer.json").write_text(json.dumps({"text": answer}))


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
