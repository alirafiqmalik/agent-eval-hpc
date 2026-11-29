"""Stage the pinned corpus and build the shared offline Telco-RAG index."""

import fcntl
import hashlib
import json
import os
from dataclasses import asdict
from itertools import batched
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .corpus import DB_SHA256, DB_URL, iter_chunks
from .embedder import BATCH_SIZE, EMBEDDER_FILES, EMBEDDER_ID, EMBEDDER_REVISION, Embedder
from .index import INDEX_CONFIG, INDEX_FILES, index_path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_database(path: Path) -> None:
    if path.is_file() and sha256(path) == DB_SHA256:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=path.parent) as directory:
            download = Path(directory) / path.name
            with urlopen(DB_URL, timeout=120) as response, download.open("wb") as output:
                copyfileobj(response, output)
            if sha256(download) != DB_SHA256:
                raise ValueError("Documents.db SHA-256 mismatch")
            download.replace(path)
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Stage the SHA-256-verified database from a network-enabled machine: "
            f"curl -fL '{DB_URL}' -o '{path}'"
        ) from error


def ensure_embedder() -> None:
    from huggingface_hub import hf_hub_download

    for filename in EMBEDDER_FILES:
        options = {"repo_id": EMBEDDER_ID, "revision": EMBEDDER_REVISION, "filename": filename}
        try:
            hf_hub_download(**options, local_files_only=True)
        except OSError:
            try:
                hf_hub_download(**options)
            except Exception as error:
                raise RuntimeError(
                    "Stage the embedding snapshot from a network-enabled machine with the "
                    f"same HF_HOME: hf download {EMBEDDER_ID} --revision {EMBEDDER_REVISION} "
                    + " ".join(EMBEDDER_FILES)
                ) from error


def build_index(database: Path, directory: Path, embedder: Embedder) -> None:
    import numpy as np

    count = sum(1 for _ in iter_chunks(database))
    vectors = np.lib.format.open_memmap(
        directory / "embeddings.npy",
        mode="w+",
        dtype=INDEX_CONFIG["dtype"],
        shape=(count, embedder.dimensions),
    )
    with (directory / "chunks.jsonl").open("w") as output:
        for batch in batched(iter_chunks(database), BATCH_SIZE):
            start = batch[0].chunk_id
            vectors[start : start + len(batch)] = (
                embedder.embed([chunk.text for chunk in batch]).cpu().numpy()
            )
            for chunk in batch:
                output.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    vectors.flush()
    del vectors
    meta = {"config": INDEX_CONFIG, "chunks": count, "dimensions": embedder.dimensions}
    (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def require_gpu() -> None:
    """Embedding 271,544 chunks on CPU takes days; fail the allocation in seconds instead."""
    import torch

    if os.environ.get("TELCO_RAG_ALLOW_CPU_INDEX") != "1" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable on this node, so the index build stops here. "
            "Set TELCO_RAG_ALLOW_CPU_INDEX=1 to build on CPU anyway."
        )


def prepare(root: Path) -> Path:
    from .embedder import QwenEmbedder

    target = index_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        database = root / "corpus" / "Documents.db"
        ensure_database(database)
        ensure_embedder()
        if all((target / name).is_file() for name in INDEX_FILES):
            print(f"Index already prepared at {target}; nothing to do.")
            return target
        require_gpu()
        # Publish the whole directory only after all three files are ready.
        with TemporaryDirectory(prefix=".build-", dir=target.parent) as workspace:
            staging = Path(workspace) / "index"
            staging.mkdir()
            build_index(database, staging, QwenEmbedder())
            if target.exists():
                target.rename(Path(workspace) / "incomplete")
            staging.rename(target)
        print(f"Prepared index at {target}")
        return target


if __name__ == "__main__":
    prepare(Path(os.environ["EVAL_DATA_ROOT"]) / "telecom-qa")
