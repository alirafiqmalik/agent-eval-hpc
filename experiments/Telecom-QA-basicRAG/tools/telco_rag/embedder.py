from collections.abc import Sequence
from typing import Protocol

EMBEDDER_ID = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDER_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
EMBEDDER_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
QUERY_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
MAX_LENGTH = 8192
BATCH_SIZE = 32


class Embedder(Protocol):
    device: str
    dimensions: int

    def embed(self, texts: Sequence[str], *, query: bool = False): ...

    def count_tokens(self, text: str) -> int: ...


class QwenEmbedder:
    dimensions = 1024

    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        options = {"revision": EMBEDDER_REVISION, "local_files_only": True}
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDER_ID, padding_side="left", **options)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(EMBEDDER_ID, dtype=dtype, **options)
        self.model = self.model.to(self.device).eval()

    def embed(self, texts: Sequence[str], *, query: bool = False):
        torch = self.torch
        batches = []
        with torch.inference_mode():
            for offset in range(0, len(texts), BATCH_SIZE):
                batch = list(texts[offset : offset + BATCH_SIZE])
                if query:
                    batch = [f"Instruct: {QUERY_INSTRUCTION}\nQuery:{text}" for text in batch]
                tokens = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**tokens, use_cache=False).last_hidden_state
                # With left padding the last position is the last non-padding token.
                pooled = hidden[:, -1].float()
                batches.append(torch.nn.functional.normalize(pooled, dim=-1))
        if not batches:
            return torch.empty((0, self.dimensions), device=self.device)
        return torch.cat(batches)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False, verbose=False))
