"""Prompt templates from Telco-RAG and DeepSpecs Appendix A.4."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Option:
    id: int
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    kind: Literal["mcq", "open"]
    question: str
    options: tuple[Option, ...]


NO_CONTEXT = "NO CONTEXT"


def rephrase(question: str) -> str:
    return f"Rephrase the question to be clear and concise:\n\n{question}"


def candidates(question: str, query: str, context: str) -> str:
    return f"""
Provide all the possible answers to the following question considering your knowledge and the text provided.
Question: {query}
Considering the following context:
{context}
Provide all the possible answers to the following question considering your knowledge and the text provided.
Question: {question}
Ensure none of the answers provided contradicts your knowledge and each answer has at most 100 characters.
"""  # noqa: E501


def final(item: Question, query: str, context: str) -> str:
    if item.kind == "open":
        return f"""Answer the following question in about 200 words.
- Explain the reasoning behind your answer.
- If possible, provide context, background information, or insights that may enhance understanding.
- Use the context below if it is relevant; otherwise rely on general knowledge.
{context}

Question: {item.question}"""  # noqa: E501

    options = "\n".join(f"{option.id}: {option.text}" for option in item.options)
    return f"""
Please provide the answers to the following multiple choice question.
{query}

Considering the following context:
{context}

Please provide the answers to the following multiple choice question.
{item.question}

Options:
Write only the option number corresponding to the correct answer:
{options}

Answer format should be: Answer option <option_id>
"""
