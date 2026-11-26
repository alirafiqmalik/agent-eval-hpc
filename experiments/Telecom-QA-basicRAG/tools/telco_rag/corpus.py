import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

CHUNK_SIZE = 500
OVERLAP = 25
SEPARATORS = re.compile(r'[\s,.\-!?\[\]\(\){}":;<>]+')
SUMMARIES = "Summaries"
CORPUS_REVISION = "b8d598e50cada8aaa4de641abbec77bef6b51839"
DB_URL = f"https://huggingface.co/datasets/netop/3GPP-R18/resolve/{CORPUS_REVISION}/Documents.db"
DB_SHA256 = "8ac27d76aa9018e53cae6e29f64b6ab43ad312e4c575abddd6cbcb8db2528d17"


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    doc_id: str
    series: str
    text: str
    source: str


def split_text(text: str) -> Iterator[str]:
    start = 0
    while start < len(text) - OVERLAP:
        end = min(start + CHUNK_SIZE, len(text))
        if match := SEPARATORS.search(text, end):
            end = match.end()
        yield text[start:end]
        start = end - OVERLAP
        if match := SEPARATORS.search(text, start - 1):
            start = match.start() + 1


def iter_chunks(path: Path) -> Iterator[Chunk]:
    uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        chunk_id = 0
        for doc_id, data in conn.execute("SELECT id, data FROM Standard ORDER BY id"):
            document = json.loads(data)
            source = document["source"]
            prefix = source[:2]
            series = prefix if prefix.isdigit() else SUMMARIES
            for text in split_text(document["text"]):
                yield Chunk(chunk_id, doc_id, series, text, source)
                chunk_id += 1
