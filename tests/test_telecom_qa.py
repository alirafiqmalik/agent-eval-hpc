import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/Telecom-QA-basicRAG"


def load(relative, name):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def download(monkeypatch):
    module = load("tasks/download.py", "download")
    monkeypatch.setitem(sys.modules, "download", module)
    return module


@pytest.fixture
def teleqna(download):
    records = {
        "question 42": {
            "question": "Which fictional link is active?",
            "option 4": "Green",
            "option 1": "Blue",
            "answer": "option 4: Alternate spelling",
            "explanation": "PRIVATE RATIONALE",
            "category": "Synthetic",
        }
    }
    return list(download.normalize_teleqna(records))


def test_teleqna_normalizer(teleqna):
    [item] = teleqna
    assert item["id"] == "teleqna-00042"
    assert item["answer_id"] == 4
    assert item["options"] == [{"id": 1, "text": "Blue"}, {"id": 4, "text": "Green"}]
    assert item["reference"] is None


def test_deepspecs_mirror_and_rewrite(download, tmp_path, monkeypatch):
    thread = "https://www.telecomhall.net/t/synthetic-topic/123/7"
    topic = "https://www.telecomhall.net/t/synthetic-topic/123.json"
    other = "https://example.test/extra"
    [item] = download.normalize_deepspecs(
        [{"question": "Synthetic question", "ground_truth": f"Read {other}", "source": thread}]
    )
    source_hash = hashlib.sha256(thread.encode()).hexdigest()[:12]
    thread_text = f"sources/text/www.telecomhall.net/{source_hash}__t__synthetic-topic__123__7.txt"
    assert item["source_paths"][0] == thread_text
    assert item["reference"] == f"Read {item['source_paths'][1]}"
    assert download.topic_json_url(thread) == topic

    calls = []
    page = b"<script>SHOULD DISAPPEAR</script><p>Plain &amp; clean</p>"

    def fetch(_self, url):
        calls.append(url)
        data = page
        if url == topic:
            posts = [{"post_number": 1, "cooked": page.decode()}]
            data = json.dumps({"post_stream": {"posts": posts}}).encode()
        return data, {
            "final_url": url,
            "status": 200,
            "content_type": "text/html",
            "fetched_at": "synthetic time",
        }

    monkeypatch.setattr(download.Fetcher, "fetch", fetch)
    download.mirror(tmp_path, [other, thread])
    assert calls == [other, thread, topic]
    assert (tmp_path / thread_text).read_text() == "Post 1\nPlain & clean\n"
    manifest = tmp_path / "sources/manifest.jsonl"
    rows = download.read_jsonl(manifest)
    assert len(rows) == 2
    assert rows[1]["sha256"] == hashlib.sha256(page).hexdigest()
    assert (tmp_path / rows[1]["raw_path"]).read_bytes() == page
    before = manifest.stat().st_mtime_ns
    download.mirror(tmp_path, [other, thread])
    assert calls == [other, thread, topic]
    assert manifest.stat().st_mtime_ns == before


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2", (2, "ok")),
        ("Answer option 2", (2, "ok")),
        ("Option 1 is wrong. Answer option 2", (2, "ok")),
        ("Answer option 4: Both option 1 and option 3", (4, "ok")),
        ("Earlier answer: 4\noption 2", (2, "ok")),
        ("Answer option 8", (None, "ambiguous")),
        ("8", (None, "ambiguous")),
        ("My pick is option 2", (None, "ambiguous")),
        ("Answeroption 2", (None, "ambiguous")),
        ("Answer option 3\nThis is because option 1 covers only LTE.", (3, "ok")),
        ("**Answer option 2**", (2, "ok")),
        ("Answer: Option 3", (3, "ok")),
        ("Reasoning first.\n\nAnswer option 1\n\nWhy not option 4: it is LTE.", (1, "ok")),
        ("", (None, "missing")),
    ],
)
def test_grader_extracts_final_answer(text, expected):
    grade = load("tools/verifier/grade.py", "telecom_grader")
    assert grade.extract(text, (1, 2, 3, 4)) == expected


def test_generated_tasks_and_oracles(download, teleqna, tmp_path):
    generator = load("tasks/generate.py", "telecom_generator")
    open_item = download.item(
        "deepspecs",
        0,
        3,
        "Synthetic",
        "open",
        "Explain the fictional radio.",
        reference="Gold with apostrophe: radio's reply.\n`literal` $(echo hello)",
        source_paths=["sources/text/example.test/example.txt"],
    )
    download.write_jsonl(tmp_path / "offline/teleqna.jsonl", teleqna)
    download.write_jsonl(tmp_path / "offline/deepspecs.jsonl", [open_item])
    stale = tmp_path / "tasks/teleqna/teleqna-00000/task.toml"
    stale.parent.mkdir(parents=True)
    stale.touch()
    generator.generate(tmp_path)
    assert not stale.parent.exists()

    for item in [*teleqna, open_item]:
        task = tmp_path / "tasks" / item["benchmark"] / item["id"]
        assert {str(path.relative_to(task)) for path in task.rglob("*") if path.is_file()} == {
            "instruction.md",
            "task.toml",
            "environment/.gitkeep",
            "solution/solve.sh",
            "tests/test.sh",
            "tests/grade.py",
            "tests/expected.json",
        }
        text = (task / "instruction.md").read_text()
        assert "PRIVATE RATIONALE" not in text and "Gold with apostrophe" not in text
        assert "sources/text" not in text
        [payload] = re.findall(r"```json\n(.*?)\n```", text, re.S)
        assert json.loads(payload) == {
            key: item[key] for key in ("id", "benchmark", "kind", "question", "options")
        }
        config = tomllib.loads((task / "task.toml").read_text())
        assert config["metadata"]["benchmark"] == item["benchmark"]
        assert config["environment"]["docker_image"] == generator.IMAGE
        assert config["agent"]["timeout_sec"] == 900
        logs = tmp_path / item["id"]
        command = [
            sys.executable,
            "-I",
            str(task / "tests/grade.py"),
            "--logs",
            str(logs),
            "--tests",
            str(task / "tests"),
        ]
        subprocess.run(command, check=True)
        details = logs / "verifier/details.json"
        assert json.loads(details.read_text())["extraction"] == "missing"
        subprocess.run(
            [task / "solution/solve.sh"],
            check=True,
            env={**os.environ, "TELECOM_LOGS_DIR": str(logs)},
        )
        subprocess.run(command, check=True)
        reward = json.loads((logs / "verifier/reward.json").read_text())
        if item["kind"] == "open":
            assert reward == {"answered": 1}
            assert json.loads(details.read_text())["lexical_f1"] == 1.0
        else:
            assert reward == {"reward": 1}
            assert "4. Green" in text


def test_summary_requires_scores_for_all_locked_cells(tmp_path):
    summary = load("tools/eval/summarize.py", "telecom_summary")
    job = tmp_path / "logs/synthetic-job"
    job.mkdir(parents=True)
    agent = {"import_path": "telco_rag.agent:ClosedBookAgent"}
    slots = ("teleqna-00000", "deepspecs-000", "teleqna-00001")
    (job / "lock.json").write_text(
        json.dumps({"trials": [{"agent": agent, "task": {"name": name}} for name in slots]})
    )

    def trial(name, rewards=None):
        path = job / name
        path.mkdir(exist_ok=True)
        (path / "result.json").write_text(
            json.dumps({"task_name": name, "config": {"agent": agent}, "verifier_result": rewards})
        )

    trial(slots[0], {"rewards": {"reward": 0}})
    trial(slots[1])
    summary.summarize(tmp_path)
    path = tmp_path / "results/summary.json"
    report = json.loads(path.read_text())
    assert report["complete"] is False
    assert {cell["task"] for cell in report["missing"]} == set(slots[1:])
    trial(slots[1], {"rewards": {"answered": 1}})
    trial(slots[2], {"rewards": {"reward": 1}})
    summary.summarize(tmp_path)
    report = json.loads(path.read_text())
    assert report["complete"] is True
    assert (report["expected_total"], report["total"], report["passed"]) == (3, 3, 1)
    assert report["by_agent"]["closed-book"]["teleqna"] == {
        "expected": 2,
        "scored": 2,
        "missing": 0,
        "reward": 1,
    }


def test_summary_rejects_scores_graded_for_another_task(tmp_path):
    summary = load("tools/eval/summarize.py", "telecom_summary_contamination")
    job = tmp_path / "logs/synthetic-job"
    job.mkdir(parents=True)
    agent = {"import_path": "telco_rag.agent:BasicRagAgent"}
    (job / "lock.json").write_text(
        json.dumps({"trials": [{"agent": agent, "task": {"name": "teleqna-00007"}}]})
    )
    trial = job / "teleqna-00007__x"
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(
        json.dumps(
            {
                "task_name": "teleqna-00007",
                "config": {"agent": agent},
                "verifier_result": {"rewards": {"reward": 1}},
            }
        )
    )
    (trial / "verifier/details.json").write_text(json.dumps({"id": "teleqna-00042"}))
    summary.summarize(tmp_path)
    report = json.loads((tmp_path / "results/summary.json").read_text())
    assert report["complete"] is False
    assert report["contaminated"] == [{"job": "synthetic-job", "trial": "teleqna-00007__x"}]
    assert report["by_agent"]["basic-rag"]["teleqna"]["scored"] == 0
