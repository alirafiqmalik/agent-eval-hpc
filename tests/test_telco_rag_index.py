import json
import os
import sqlite3
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "experiments/Telecom-QA-basicRAG/tools"


@pytest.fixture
def telco_tools(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))


@pytest.fixture
def tiny_corpus(tmp_path):
    database = tmp_path / "corpus" / "Documents.db"
    database.parent.mkdir()
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE Standard (id TEXT PRIMARY KEY, data TEXT)")
        for doc_id, text in [
            ("rel_17.docx", "Summary of release seventeen; the core network is changed."),
            ("23.001.docx", "A network architecture overview for mobile networking."),
            ("22.001.docx", "Service requirements for Universal Mobile Telecommunications."),
        ]:
            row = {"id": doc_id, "source": doc_id, "text": text}
            connection.execute("INSERT INTO Standard VALUES (?, ?)", (doc_id, json.dumps(row)))
    return database


class FakeEmbedder:
    device = "cpu"
    dimensions = 2

    def __init__(self, torch):
        self.torch = torch
        self.calls = []

    def embed(self, texts, *, query=False):
        self.calls.append((list(texts), query))
        rows = [[0.0, 1.0] if "requirements" in text.lower() else [1.0, 0.0] for text in texts]
        return self.torch.tensor(rows, dtype=self.torch.float32).reshape(-1, self.dimensions)

    def count_tokens(self, text):
        return len(text.split())


def test_splitter_and_sqlite_order(telco_tools, tiny_corpus):
    from telco_rag.corpus import SUMMARIES, iter_chunks, split_text

    text = "x" * 502 + ", " + "x" * 45 + "."
    assert list(split_text(text)) == [text[:504], text[503:]]
    chunks = list(iter_chunks(tiny_corpus))
    assert [chunk.chunk_id for chunk in chunks] == [0, 1, 2]
    assert [chunk.series for chunk in chunks] == ["22", "23", SUMMARIES]
    assert list(split_text("x" * 25)) == []


def test_real_corpus_chunk_count(telco_tools):
    from telco_rag.corpus import iter_chunks

    database = Path(
        os.getenv("TELCO_RAG_TEST_DB", "experiments/private/telecom-qa/raw/Documents.db")
    )
    if not database.is_file():
        pytest.skip("Pinned local Documents.db is absent")
    assert sum(1 for _ in iter_chunks(database)) == 271_544


def test_prepare_and_search(telco_tools, tiny_corpus, tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from telco_rag import embedder, prepare
    from telco_rag.index import SearchIndex

    fake = FakeEmbedder(torch)
    monkeypatch.setenv("TELCO_RAG_ALLOW_CPU_INDEX", "1")
    monkeypatch.setattr(prepare, "DB_SHA256", prepare.sha256(tiny_corpus))
    monkeypatch.setattr(prepare, "ensure_embedder", lambda: None)
    monkeypatch.setattr(embedder, "QwenEmbedder", lambda: fake)
    index_path = prepare.prepare(tmp_path)
    assert fake.calls and len(fake.calls) == 1
    assert prepare.prepare(tmp_path) == index_path
    assert len(fake.calls) == 1
    assert "nothing to do" in capsys.readouterr().out

    index = SearchIndex(index_path, "cpu")
    vector = torch.tensor([1.0, 0.0])
    assert index.search(vector, 1)[0] in [(1, 1.0), (2, 1.0)]
    assert index.search(vector, 10, {"22"}) == [(0, 0.0)]
    assert index.search(vector, 10, {"25"}) == []


def test_prepare_refuses_a_cpu_index_build_on_a_gpu_job(telco_tools, monkeypatch):
    torch = pytest.importorskip("torch")
    from telco_rag import prepare

    monkeypatch.delenv("TELCO_RAG_ALLOW_CPU_INDEX", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        prepare.require_gpu()
