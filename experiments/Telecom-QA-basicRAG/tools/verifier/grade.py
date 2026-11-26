"""Score one offline telecom answer."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

OPTION_IDS = ()
EXPLICIT = re.compile(
    r"(?:^|[.!?]\s+)[\s*_#>`-]*answer(?:\s*:\s*|\s+)(?:option\s*)?\**\s*([0-9]+)\b",
    re.I | re.M,
)
OPTION = re.compile(r"^\s*option\s+([0-9]+)\b", re.I)


def extract(text, option_ids):
    text = text.strip()
    if not text:
        return None, "missing"
    final_line = text.splitlines()[-1]
    explicit = EXPLICIT.findall(final_line)
    option = OPTION.match(final_line)
    if explicit:
        number = explicit[-1]
    elif option:
        number = option[1]
    elif re.fullmatch(r"[0-9]+", text):
        number = text
    elif anywhere := EXPLICIT.findall(text):
        # An answer line followed by an explanation still names the choice.
        number = anywhere[-1]
    else:
        return None, "ambiguous"
    # Compare strings to bound conversion even for arbitrarily long model replies.
    number = number.lstrip("0") or "0"
    for option_id in option_ids:
        if str(option_id) == number:
            return option_id, "ok"
    return None, "ambiguous"


def lexical_f1(text, reference):
    first = Counter(re.findall(r"\w+", text.casefold()))
    second = Counter(re.findall(r"\w+", reference.casefold()))
    total = first.total() + second.total()
    return 2 * (first & second).total() / total if total else 0.0


def grade(text, expected, option_ids):
    details = {field: expected[field] for field in ("id", "benchmark", "category", "kind")}
    if expected["kind"] == "mcq":
        predicted, extraction = extract(text, option_ids)
        gold = expected["answer_id"]
        score = {"reward": int(predicted == gold)}
        f1 = None
    else:
        gold = expected["reference"]
        predicted = None
        answered = bool(text.strip())
        extraction = "open" if answered else "missing"
        score = {"answered": int(answered)}
        f1 = lexical_f1(text, gold)
    details.update(
        gold=gold,
        predicted_option=predicted,
        extraction=extraction,
        lexical_f1=f1,
        answer_chars=len(text),
    )
    return score, details


def read_answer(path):
    try:
        answer = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return ""
    text = answer.get("text") if isinstance(answer, dict) else None
    return text if isinstance(text, str) else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("/logs"))
    parser.add_argument("--tests", type=Path, default=Path("/tests"))
    args = parser.parse_args()
    expected = json.loads((args.tests / "expected.json").read_text(encoding="utf-8"))
    score, details = grade(read_answer(args.logs / "agent/answer.json"), expected, OPTION_IDS)
    output = args.logs / "verifier"
    output.mkdir(parents=True, exist_ok=True)
    for filename, value in (("details.json", details), ("reward.json", score)):
        (output / filename).write_text(
            json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
