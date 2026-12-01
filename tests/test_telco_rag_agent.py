import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories.trajectory import Trajectory
from test_telco_rag_index import FakeEmbedder

pytest_plugins = ("test_telco_rag_index",)


class FakeEnvironment:
    async def exec(self, *args, **kwargs):
        pytest.fail("Host-side agent unexpectedly called the task environment")


@pytest.fixture
def endpoint(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            assert self.path == "/v1/models"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"served-model"}]}')

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(payload)
            prompt = payload["messages"][0]["content"]
            if prompt.startswith("Rephrase"):
                parts = ['"What is ', 'the network architecture?"']
            elif "Provide all the possible answers" in prompt:
                parts = ["Candidate: ", "Network architecture"]
            else:
                parts = ["Answer ", "option 2"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for part in parts:
                event = {"choices": [{"delta": {"content": part}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":23,"completion_tokens":4,'
                b'"prompt_tokens_details":{"cached_tokens":7}}}\n\n'
                b"data: [DONE]\n\n"
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "local-test")
        try:
            yield requests
        finally:
            server.shutdown()
            thread.join()


def task_instruction():
    task = {
        "id": "teleqna-00000",
        "benchmark": "teleqna",
        "kind": "mcq",
        "question": "What is the original network question?",
        "options": [{"id": 1, "text": "Wrong"}, {"id": 2, "text": "Right"}],
    }
    return (
        "Evaluate the question.\n```json\n"
        + json.dumps(task)
        + "\n```\n"
        + ('\nAppended system instructions\n```json\n{"ignored":true}\n```\n')
    )


def test_first_json_fence(telco_tools):
    from telco_rag.agent import parse_instruction

    item = parse_instruction(task_instruction().replace("\n", "\r\n"))
    assert item.id == "teleqna-00000"
    assert [option.text for option in item.options] == ["Wrong", "Right"]


def test_parse_open_question_without_options(telco_tools):
    from telco_rag.agent import parse_instruction

    task = {"id": "telco-dpr-000000", "kind": "open", "question": "What is the timer?"}
    item = parse_instruction(f"```json\n{json.dumps(task)}\n```\n")
    assert (item.id, item.kind, item.question, item.options) == (
        task["id"],
        "open",
        task["question"],
        (),
    )


def test_deepspecs_prompt(telco_tools):
    from telco_rag.prompts import NO_CONTEXT, Question, final

    question = Question("deepspecs-000", "open", "How does 5G work?", ())
    prompt = final(question, "Unused rephrase", NO_CONTEXT)
    assert prompt.startswith("Answer the following question in about 200 words.")
    assert "NO CONTEXT\n\nQuestion: How does 5G work?" in prompt


@pytest.mark.parametrize(
    ("agent_class", "condition", "kinds", "passes"),
    [
        ("ClosedBookAgent", "closed-book", ["final"], 0),
        ("BasicRagAgent", "basic-rag", ["final"], 1),
        ("TelcoRagAgent", "telco-rag", ["rephrase", "candidates", "final"], 2),
    ],
)
def test_harbor_agents(
    telco_tools,
    endpoint,
    tiny_corpus,
    tmp_path,
    monkeypatch,
    agent_class,
    condition,
    kinds,
    passes,
):
    from telco_rag import agent
    from telco_rag.index import SearchIndex
    from telco_rag.pipeline import DEVIATIONS, Retrieval
    from telco_rag.prepare import build_index

    resources = tmp_path / "resources"
    if passes:
        torch = pytest.importorskip("torch")
        pytest.importorskip("numpy")
        fake = FakeEmbedder(torch)
        index_dir = tmp_path / "fake-index"
        index_dir.mkdir()
        build_index(tiny_corpus, index_dir, fake)
        resources.mkdir()
        (resources / "glossary.json").write_text(
            json.dumps({"terms": {"network architecture": "structure"}, "abbreviations": {}})
        )
        (resources / "series.json").write_text(
            json.dumps({"22": "Service requirements", "23": "Network", "25": "Network"})
        )
        monkeypatch.setenv("EVAL_DATA_ROOT", str(tmp_path))
        monkeypatch.setattr(
            agent, "_load_retrieval", lambda root: Retrieval(fake, SearchIndex(index_dir, "cpu"))
        )
    else:
        monkeypatch.delenv("EVAL_DATA_ROOT", raising=False)

    logs = tmp_path / "logs"
    instance = getattr(agent, agent_class)(logs_dir=logs, resources_dir=resources, top_k=10)
    context = AgentContext()
    asyncio.run(instance.run(task_instruction(), FakeEnvironment(), context))

    assert json.loads((logs / "answer.json").read_text()) == {"text": "Answer option 2"}
    trace = json.loads((logs / "rag_trace.json").read_text())
    trajectory = Trajectory.model_validate_json((logs / "trajectory.json").read_text())
    assert [step.extra["kind"] for step in trajectory.steps] == kinds
    assert len(trace["passes"]) == passes
    assert len(endpoint) == len(kinds)
    for request, step in zip(endpoint, trajectory.steps, strict=True):
        assert request["model"] == "served-model"
        assert request["stream_options"] == {"include_usage": True}
        assert request["chat_template_kwargs"] == {"enable_thinking": False}
        assert (request["temperature"], request["top_p"], request["top_k"]) == (0.7, 0.8, 20)
        assert step.metrics.cached_tokens == 7
        assert step.extra["finish_reason"] == "stop"
        assert 0 < step.extra["ttft_s"] <= step.extra["latency_s"]

    final_prompt = endpoint[-1]["messages"][0]["content"]
    assert "1: Wrong\n2: Right" in final_prompt
    assert "What is the original network question?" in final_prompt
    assert ("NO CONTEXT" in final_prompt) == (passes == 0)
    assert context.n_input_tokens == 23 * len(kinds)
    assert context.n_output_tokens == 4 * len(kinds)
    assert context.n_cache_tokens == 7 * len(kinds)
    assert context.metadata == {
        "condition": condition,
        "served_model": "served-model",
        "deviations": DEVIATIONS,
        "call_count": len(kinds),
    }

    if condition == "basic-rag":
        assert trace["queries"] == ["What is the original network question?"]
    if condition == "telco-rag":
        assert trace["glossary_terms"] == ["network architecture"]
        assert trace["queries"][1].count("Candidate: Network architecture") == 1
        assert "Candidate: Network architecture" not in final_prompt
        for retrieval_pass in trace["passes"]:
            assert {row["series"] for row in retrieval_pass["routed_series"]} == {"22", "23"}
            assert {row["chunk_id"] for row in retrieval_pass["chunks"]} == {0, 1, 2}
            assert all(row["source"].endswith(".docx") for row in retrieval_pass["chunks"])
            assert retrieval_pass["context_tokens"] > 0
