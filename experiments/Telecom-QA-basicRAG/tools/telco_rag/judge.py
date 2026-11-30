import asyncio
import hashlib
import json
import os
import re

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .harbor_io import read_instruction, record_usage, write_trajectory
from .llm import Call, ChatClient

# DeepSpecs, Appendix A.5 (ACL Findings 2026), with PDF line wraps retained.
PAIRWISE_PROMPT = """# Task
You are an expert in the 5G domain. You will be
provided with a 5G-related question, an
expert-written reference answer, and two
candidate answers to evaluate. Your task is to
determine which candidate answer is better
based on the reference answer and the following
criteria:
- **Answer Accuracy**: How factually correct is
each candidate answer compared to the reference
answer? Are there any inaccuracies, omissions,
or misleading statements?
- **Explanation Helpfulness**: How well does
each candidate answer explain the reasoning
behind itself? Does it provide useful context,
background information, or insights that
enhance understanding of the answer?

# Question
{question}

# Reference Answer
{ground_truth}

# Candidate Answers
- Answer A: {answer_a}
- Answer B: {answer_b}

# Instructions
Provide brief reasoning based on the criteria
above, followed by your final decision in the
format below:
```
Reasoning: <Your brief reasoning>
Judgment: <"Answer A" or "Answer B">
```"""

POINTWISE_PROMPT = """You are an expert grader for 5G telecommunications questions.
Grade the predicted answer against the ground truth on a scale from 0 to 5.

Question: {question}
Ground Truth Answer: {ground_truth}
Predicted Answer: {predicted_answer}

Award points based on factual correctness, completeness, technical accuracy of
terminology, and coverage of key points in the ground truth. Award 5 for a fully
correct and complete answer, 0 for an entirely incorrect or irrelevant answer,
and partial credit for answers between these extremes.

Return only a JSON object with a numeric "score" from 0 to 5 and a
"grading_reasoning" string explaining the score."""

POINTWISE_DEVIATION = (
    "Reference-based 0–5 scoring replaces the question-specific Appendix A.6 rubric."
)

RUBRIC_AUTHOR_PROMPT = """Design a question-specific five-point rubric for the 5G question below.
Use the reference to identify the required concept, explanation, technical accuracy and coverage.
Assign positive weights totaling exactly five points. Return JSON only, with total_points
and a criteria array of objects containing description and points.

Question: {question}
Reference answer: {reference}"""

RUBRIC_SCORE_PROMPT = """Evaluate this 5G answer against the reference and the supplied rubric.

Question: {question}
Reference answer: {ground_truth}
Candidate answer: {predicted_answer}

Rubric (5 points total)
{criteria}

Award credit criterion by criterion. Deduct for factual errors, contradictions or missing
details. Return only JSON with a numeric score in [0, 5] and grading_reasoning describing
the credit awarded for each criterion."""

VERDICT = re.compile(r'^\s*(?:Judgment:\s*)?["\x27]?Answer\s+([AB])["\x27]?\.?\s*$', re.I)


def unfence(text: str) -> str:
    return re.sub(r"^\s*```(?:json)?\s*$", "", text, flags=re.I | re.M).strip()


def parse_verdict(text: str) -> str | None:
    lines = unfence(text).splitlines()
    match = VERDICT.fullmatch(lines[-1]) if lines else None
    return match[1].upper() if match else None


SCORE_FIELD = re.compile(r'^\s*\{\s*"score"\s*:\s*(\d+(?:\.\d+)?)\s*[,}]')


def parse_score(text: str) -> float | None:
    try:
        score = json.loads(unfence(text))
    except ValueError:
        # Reasoning text can hold invalid JSON escapes such as LaTeX "\mu"; the
        # leading score field is still unambiguous.
        match = SCORE_FIELD.match(unfence(text))
        score = float(match[1]) if match else None
    if isinstance(score, dict):
        score = score.get("score")
    return float(score) if type(score) in (int, float) and 0 <= score <= 5 else None


def rubric_key(question, reference):
    return hashlib.sha256(
        json.dumps([question, reference], ensure_ascii=False).encode()
    ).hexdigest()


def rubric_sha256(rubric):
    return hashlib.sha256(
        json.dumps(rubric, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def rubric_criteria(rubric) -> str:
    if not isinstance(rubric, dict) or type(rubric.get("total_points")) not in (int, float):
        raise ValueError("Expected a rubric object with a numeric total_points")
    criteria = rubric.get("criteria")
    if rubric["total_points"] != 5 or not isinstance(criteria, list) or not criteria:
        raise ValueError("Expected a five-point rubric with at least one criterion")
    weights = []
    lines = []
    for criterion in criteria:
        if not isinstance(criterion, dict):
            raise ValueError("Expected a rubric criterion object")
        text, points = criterion.get("description"), criterion.get("points")
        if not isinstance(text, str) or not text.strip() or type(points) not in (int, float):
            raise ValueError("Rubric criteria require a description and a numeric weight")
        if not 0 < points <= 5:
            raise ValueError("Rubric weights must be positive and at most five")
        weights.append(points)
        lines.append(f"- {points:g} points | {text.strip()}")
    if abs(sum(weights) - 5) > 1e-9:
        raise ValueError("Rubric weights must total five points")
    return "\n".join(lines)


class PairwiseJudgeAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True)

    def __init__(
        self,
        *args,
        enable_thinking=None,
        reasoning_effort="low",
        seed_salt="",
        concurrency=8,
        max_tokens=2048,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if concurrency < 1:
            raise ValueError("Judge concurrency must be positive")
        self.enable_thinking = enable_thinking
        self.seed_salt = seed_salt
        self.reasoning_effort = reasoning_effort
        self.concurrency = concurrency
        self.max_tokens = max_tokens

    @staticmethod
    def name() -> str:
        return "deepspecs-judge"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        item = read_instruction(instruction)
        candidates = {entry["label"]: entry["text"] for entry in item["candidates"]}
        fields = {"question": item["question"], "ground_truth": item["reference"]}
        rubric = item.get("rubric")
        criteria = rubric_criteria(rubric) if rubric is not None else None
        limit = asyncio.Semaphore(self.concurrency)
        calls: list[Call] = []

        async def complete(kind, prompt):
            async with limit:
                call = await client.complete(
                    item["id"],
                    kind,
                    prompt,
                    self.max_tokens,
                    enable_thinking=self.enable_thinking,
                    reasoning_effort=self.reasoning_effort,
                    seed_salt=self.seed_salt,
                )
                calls.append(call)
                return call.text

        async def pair(a, b, order):
            first, second = (a, b) if order == "ab" else (b, a)
            prompt = PAIRWISE_PROMPT.format(
                **fields, answer_a=candidates[first], answer_b=candidates[second]
            )
            raw = await complete(f"judge:pair:{a}:{b}:{order}", prompt)
            return dict(a=a, b=b, order=order, verdict=parse_verdict(raw), raw_excerpt=raw[-500:])

        async def point(label):
            prompt = (POINTWISE_PROMPT if criteria is None else RUBRIC_SCORE_PROMPT).format(
                **fields, predicted_answer=candidates[label], criteria=criteria
            )
            raw = await complete(f"judge:pointwise:{label}", prompt)
            return dict(label=label, score=parse_score(raw))

        client = ChatClient(
            self._get_env("OPENAI_BASE_URL") or os.environ["OPENAI_BASE_URL"],
            self._get_env("OPENAI_API_KEY") or os.environ["OPENAI_API_KEY"],
        )
        try:
            await client.discover_model()
            async with asyncio.TaskGroup() as group:
                pairs = [
                    group.create_task(pair(a, b, order))
                    for a, b in item["comparisons"]
                    for order in ("ab", "ba")
                ]
                points = [group.create_task(point(label)) for label in item["pointwise"]]
        finally:
            await client.http.aclose()
            context.metadata = {
                "served_model": client.model,
                "deviations": [POINTWISE_DEVIATION] if rubric is None else [],
                "call_count": len(calls),
            }
            record_usage(context, calls)
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(write_trajectory, self, client.model, calls)

        judgments = {
            "pairs": [task.result() for task in pairs],
            "pointwise": [task.result() for task in points],
        }
        if rubric is not None:
            judgments["rubric_sha256"] = rubric_sha256(rubric)
        (self.logs_dir / "judgments.json").write_text(json.dumps(judgments, ensure_ascii=False))
        (self.logs_dir / "answer.json").write_text(json.dumps({"text": "judged"}))
