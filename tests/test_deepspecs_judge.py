import asyncio
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories.trajectory import Trajectory
from test_telco_rag_index import TOOLS


@pytest.fixture
def judge_endpoint(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            assert self.path == "/v1/models"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"judge-model"}]}')

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(payload)
            prompt = payload["messages"][0]["content"]
            if "- Answer A: blue" in prompt:
                text = 'Reasoning: Blue matches.\nJudgment: "Answer A"'
            elif "- Answer A: green" in prompt:
                text = "Reasoning: Blue matches.\nJudgment: Answer B"
            elif "Predicted Answer: blue" in prompt or "Candidate answer: blue" in prompt:
                text = '```json\n{"score": 4.5, "grading_reasoning": "Close."}\n```'
            else:
                text = "cannot grade"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for fragment in (text[:4], text[4:]):
                event = {"choices": [{"delta": {"content": fragment}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":4,'
                b'"prompt_tokens_details":{"cached_tokens":2}}}\n\n'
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


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"reasoning_effort": None},
        {"reasoning_effort": None, "enable_thinking": False, "seed_salt": "repeat"},
    ],
)
def test_harbor_judge(tmp_path, monkeypatch, judge_endpoint, settings):
    monkeypatch.syspath_prepend(str(TOOLS))
    from telco_rag.judge import PairwiseJudgeAgent, parse_score, parse_verdict

    item = dict(
        id="deepspecs-000",
        question="What link?",
        reference="blue",
        candidates=[dict(label="c01", text="blue"), dict(label="c02", text="green")],
        comparisons=[["c01", "c02"]],
        pointwise=["c01", "c02"],
    )
    logs = tmp_path / "agent"
    agent = PairwiseJudgeAgent(logs_dir=logs, concurrency=2, **settings)
    context = AgentContext()
    asyncio.run(agent.run(f"```json\n{json.dumps(item)}\n```\n\n```json\n{{}}\n```", None, context))
    output = json.loads((logs / "judgments.json").read_text())
    assert [(row["order"], row["verdict"]) for row in output["pairs"]] == [("ab", "A"), ("ba", "B")]
    assert [row["score"] for row in output["pointwise"]] == [4.5, None]
    assert json.loads((logs / "answer.json").read_text()) == {"text": "judged"}
    assert parse_verdict("Judgment: Answer A or Answer B") is None
    assert parse_score('{"score": 6}') is None
    assert parse_score("0") == 0
    # A LaTeX escape in the reasoning makes the JSON invalid; the score field still counts.
    assert parse_score('{\n  "score": 3,\n  "grading_reasoning": "uses $\\mu_{ref}$"\n}') == 3
    assert parse_score('{"score": 7, "grading_reasoning": "$\\mu$"}') is None
    assert parse_score('{"grading_reasoning": "$\\mu$", "score": 3}') is None
    assert len(judge_endpoint) == 4
    kinds = (
        "judge:pair:c01:c02:ab",
        "judge:pair:c01:c02:ba",
        "judge:pointwise:c01",
        "judge:pointwise:c02",
    )
    salt = "\0repeat" if settings.get("seed_salt") else ""
    assert {request["seed"] for request in judge_endpoint} == {
        int.from_bytes(hashlib.sha256(f"deepspecs-000\0{kind}{salt}".encode()).digest()[:4], "big")
        for kind in kinds
    }
    for request in judge_endpoint:
        assert request["model"] == "judge-model"
        if "enable_thinking" in settings:
            assert request["chat_template_kwargs"] == {"enable_thinking": False}
        else:
            assert "chat_template_kwargs" not in request
        if settings:
            assert "reasoning_effort" not in request
        else:
            assert request["reasoning_effort"] == "low"
    assert (context.n_input_tokens, context.n_output_tokens, context.n_cache_tokens) == (36, 16, 8)
    trajectory = Trajectory.model_validate_json((logs / "trajectory.json").read_text())
    assert len(trajectory.steps) == 4
    assert all(step.extra["finish_reason"] == "stop" for step in trajectory.steps)


def test_judge_uses_frozen_rubric_for_pointwise_scores(tmp_path, monkeypatch, judge_endpoint):
    monkeypatch.syspath_prepend(str(TOOLS))
    from telco_rag.judge import PairwiseJudgeAgent, rubric_sha256

    rubric = {"total_points": 5, "criteria": [{"description": "Explain link color", "points": 5}]}
    item = {
        "id": "deepspecs-000",
        "question": "What link?",
        "reference": "blue",
        "candidates": [{"label": "c01", "text": "blue"}, {"label": "c02", "text": "green"}],
        "comparisons": [["c01", "c02"]],
        "pointwise": ["c01"],
        "rubric": rubric,
    }
    agent = PairwiseJudgeAgent(logs_dir=tmp_path)
    context = AgentContext()
    asyncio.run(agent.run(f"```json\n{json.dumps(item)}\n```", None, context))
    output = json.loads((tmp_path / "judgments.json").read_text())
    assert output["pointwise"] == [{"label": "c01", "score": 4.5}]
    assert output["rubric_sha256"] == rubric_sha256(rubric)
    prompts = [request["messages"][0]["content"] for request in judge_endpoint]
    assert sum("Explain link color" in prompt for prompt in prompts) == 1
    assert [pair["verdict"] for pair in output["pairs"]] == ["A", "B"]
