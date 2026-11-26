import hashlib
import json
from pathlib import Path

from .corpus import CHUNK_SIZE, DB_SHA256, OVERLAP, SEPARATORS, Chunk
from .embedder import EMBEDDER_ID, EMBEDDER_REVISION

INDEX_CONFIG = {
    "db_sha256": DB_SHA256,
    "chunk_size": CHUNK_SIZE,
    "overlap": OVERLAP,
    "separator": SEPARATORS.pattern,
    "embedder": EMBEDDER_ID,
    "revision": EMBEDDER_REVISION,
    "dtype": "float32",
}
INDEX_FILES = ("embeddings.npy", "chunks.jsonl", "meta.json")


def index_path(root: Path) -> Path:
    fingerprint = hashlib.sha256(json.dumps(INDEX_CONFIG, sort_keys=True).encode()).hexdigest()
    return root / "index" / fingerprint


class SearchIndex:
    def __init__(self, path: Path, device: str):
        import numpy as np
        import torch

        self.torch = torch
        self.device = device
        with (path / "chunks.jsonl").open() as stream:
            self.chunks = [Chunk(**json.loads(line)) for line in stream]
        vectors = np.load(path / "embeddings.npy", mmap_mode="c", allow_pickle=False)
        meta = json.loads((path / "meta.json").read_text())
        if (
            meta["config"] != INDEX_CONFIG
            or vectors.shape != (len(self.chunks), meta["dimensions"])
            or meta["chunks"] != len(self.chunks)
            or vectors.dtype != INDEX_CONFIG["dtype"]
            or any(row != chunk.chunk_id for row, chunk in enumerate(self.chunks))
        ):
            raise ValueError(f"Invalid Telco-RAG index at {path}")

        self.vectors = torch.from_numpy(vectors).to(device)
        series = sorted({chunk.series for chunk in self.chunks})
        self.series = frozenset(series)
        self._series_codes = {label: code for code, label in enumerate(series)}
        self._chunk_codes = torch.tensor(
            [self._series_codes[chunk.series] for chunk in self.chunks],
            dtype=torch.int32,
            device=device,
        )
        self._series_counts = dict.fromkeys(series, 0)
        for chunk in self.chunks:
            self._series_counts[chunk.series] += 1

    def search(self, vector, k: int, series: set[str] | None = None) -> list[tuple[int, float]]:
        available = len(self.chunks)
        scores = self.vectors @ vector
        if series is not None:
            allowed = series & self.series
            available = sum(self._series_counts[label] for label in allowed)
            codes = self.torch.tensor(
                [self._series_codes[label] for label in allowed],
                dtype=self._chunk_codes.dtype,
                device=self.device,
            )
            scores.masked_fill_(~self.torch.isin(self._chunk_codes, codes), -float("inf"))
        values, indices = scores.topk(min(k, available))
        return list(zip(indices.tolist(), values.tolist(), strict=True))
