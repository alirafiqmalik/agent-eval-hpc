import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import perf_counter

from . import prompts
from .corpus import SUMMARIES
from .embedder import Embedder
from .index import SearchIndex
from .llm import Call, ChatClient
from .resources import DEFAULT_RESOURCES

DEVIATIONS = [
    "Use vLLM OpenAI-compatible chat with seeded non-thinking Qwen3 sampling.",
    "Use Qwen3-Embedding-0.6B with query instructions in place of OpenAI embeddings.",
    "Route by cosine similarity to descriptions of the five highest-ranked non-empty series.",
    "Use exact torch inner product instead of FAISS and reuse the query vector for routing.",
    "Load the full pinned DB in stable order, including its database-only document.",
    "Search the newly routed series from the full index on pass two, including summaries.",
    "Append candidate text once and join context as passages, avoiding character joins.",
    "Render MCQ option ids with their text.",
    "Limit hits to eligible chunks so no missing-neighbor sentinel is emitted.",
    "Keep the optional validator disabled as in the paper entry point.",
    "Use the DeepSpecs Appendix A.4 answer template for open-ended tasks.",
]

STRIP_PUNCTUATION = str.maketrans("", "", """!()-[]{};:'"\\,<>./?@#$%^&*_~""")


@dataclass(frozen=True)
class Config:
    resources_dir: Path = DEFAULT_RESOURCES
    top_k: int = 10
    max_tokens_rephrase: int = 128
    max_tokens_candidates: int = 256
    max_tokens_final: int = 1024

    def __post_init__(self):
        if (
            min(
                self.top_k,
                self.max_tokens_rephrase,
                self.max_tokens_candidates,
                self.max_tokens_final,
            )
            < 1
        ):
            raise ValueError("top_k and all max_tokens limits must be positive")


@dataclass
class Trace:
    queries: list[str] = field(default_factory=list)
    glossary_terms: list[str] = field(default_factory=list)
    glossary_abbreviations: list[str] = field(default_factory=list)
    passes: list[dict] = field(default_factory=list)
    context_tokens: int = 0


class Retrieval:
    def __init__(self, embedder: Embedder, index: SearchIndex):
        self.embedder = embedder
        self.index = index
        self.lock = Lock()

    def search(self, query: str, k: int, router: "Router | None") -> tuple[str, dict]:
        with self.lock:
            start = perf_counter()
            vector = self.embedder.embed([query], query=True)[0]
            if self.embedder.device.startswith("cuda"):
                # Pooling/normalization kernels complete before the embedding timer stops.
                self.index.torch.cuda.current_stream(device=self.embedder.device).synchronize()
            embed_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            routed = router.rank(vector) if router else []
            series = {label for label, _ in routed} | {SUMMARIES} if router else None
            found = self.index.search(vector, k, series)
            search_ms = (perf_counter() - start) * 1000
            hits = []
            passages = []
            for position, (chunk_id, score) in enumerate(found, 1):
                chunk = self.index.chunks[chunk_id]
                hits.append(
                    {
                        "chunk_id": chunk_id,
                        "score": score,
                        "source": chunk.source,
                        "doc_id": chunk.doc_id,
                        "series": chunk.series,
                    }
                )
                passages.append(
                    f"Retrieval {position}:\n...{chunk.text}...\n"
                    f"This retrieval is performed from the document 3GPP {chunk.source}."
                )
            context = "\n\n".join(passages) or prompts.NO_CONTEXT
            context_tokens = self.embedder.count_tokens(context) if passages else 0
        return context, {
            "routed_series": [{"series": label, "score": score} for label, score in routed],
            "chunks": hits,
            "embed_ms": embed_ms,
            "search_ms": search_ms,
            "context_tokens": context_tokens,
        }


class Router:
    def __init__(self, retrieval: Retrieval, path: Path):
        self.glossary = json.loads((path / "glossary.json").read_text())
        descriptions = json.loads((path / "series.json").read_text())
        self.series = sorted((retrieval.index.series & descriptions.keys()) - {SUMMARIES})
        with retrieval.lock:
            self.vectors = retrieval.embedder.embed([descriptions[label] for label in self.series])

    def rank(self, vector) -> list[tuple[str, float]]:
        scores, indices = (self.vectors @ vector).topk(min(5, len(self.series)))
        return [
            (self.series[index], score)
            for index, score in zip(indices.tolist(), scores.tolist(), strict=True)
        ]

    def enhance(self, query: str, trace: Trace) -> str:
        processed = query.translate(STRIP_PUNCTUATION)
        lowercase = processed.lower()
        terms = self.glossary["terms"]
        abbreviations = self.glossary["abbreviations"]
        matched_terms = [
            term for term in terms if term.lower().translate(STRIP_PUNCTUATION) in lowercase
        ]
        matched_abbreviations = sorted(
            dict.fromkeys(word for word in processed.split() if word in abbreviations),
            key=len,
            reverse=True,
        )
        trace.glossary_terms = _without_overlaps(matched_terms)
        trace.glossary_abbreviations = _without_overlaps(matched_abbreviations)
        definitions = "\n".join(f"{term}: {terms[term]}" for term in trace.glossary_terms)
        expansions = "\n".join(
            f"{abbr}: {abbreviations[abbr]}" for abbr in trace.glossary_abbreviations
        )
        return (
            f"{query}\n\nTerms and Definitions:\n\n{definitions}\n\n\n"
            f"Abbreviations:\n\n{expansions}\n\n"
        )


def _without_overlaps(matches: list[str]) -> list[str]:
    return [
        term for term in matches if not any(term != other and term in other for other in matches)
    ]


async def run_pipeline(
    item: prompts.Question,
    client: ChatClient,
    config: Config,
    trace: Trace,
    calls: list[Call],
    retrieval: Retrieval | None = None,
    router: Router | None = None,
) -> str:
    async def complete(kind: str, prompt: str, limit: int) -> str:
        call = await client.complete(item.id, kind, prompt, limit)
        calls.append(call)
        return call.text

    async def search(query: str) -> str:
        trace.queries.append(query)
        context, search_trace = await asyncio.to_thread(
            retrieval.search, query, config.top_k, router
        )
        trace.passes.append(search_trace)
        trace.context_tokens = search_trace["context_tokens"]
        return context

    query = item.question
    context = prompts.NO_CONTEXT
    if router is not None:
        concise = await complete("rephrase", prompts.rephrase(query), config.max_tokens_rephrase)
        query = router.enhance(concise.strip().strip('"'), trace)
        context = await search(query)
        candidates = await complete(
            "candidates",
            prompts.candidates(item.question, query, context),
            config.max_tokens_candidates,
        )
        candidate_text = candidates.strip()
        enhanced = query
        if candidate_text and candidate_text != "NO":
            enhanced = f"{query}\n{candidate_text}"
        context = await search(enhanced)
    elif retrieval is not None:
        context = await search(query)

    return await complete("final", prompts.final(item, query, context), config.max_tokens_final)
