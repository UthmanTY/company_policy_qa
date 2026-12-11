"""Run the 15 test questions against the running API and write results.csv.

Two kinds of judgement go into results.csv:

1. Automatic contract checks (done by this script): the response shape,
   citations present only when answered, every cited section exists, and
   every quote appears word for word in the cited policy file.

2. Human judgement of correctness (NOT done by this script): the `outcome`
   and `notes` columns come from evaluation/review.csv, which records a
   manual review of each answer against the policy documents. If an answer
   has changed since it was reviewed, or has never been reviewed, its
   outcome is written as TO_REVIEW so it cannot be counted by accident.

Usage:
    # 1. With the service running, ask all 15 questions:
    uv run python evaluation/evaluate.py

    # 2. Review each TO_REVIEW answer against the policies, record the
    #    outcome in evaluation/review.csv, then re-grade results.csv
    #    without calling the API again:
    uv run python evaluation/evaluate.py --apply-reviews

The API URL defaults to http://127.0.0.1:$PORT/ask (PORT defaults to 8000)
and can be overridden with EVAL_API_URL.
"""

import csv
import json
import os
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "test_questions.csv"
REVIEW_FILE = PROJECT_ROOT / "evaluation" / "review.csv"
RESULTS_FILE = PROJECT_ROOT / "evaluation" / "results.csv"
POLICY_DIR = PROJECT_ROOT / "policies"

API_URL = os.getenv(
    "EVAL_API_URL",
    f"http://127.0.0.1:{os.getenv('PORT', '8000')}/ask",
)

RESULT_COLUMNS = [
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
]

VALID_OUTCOMES = {
    "correct",
    "partially_correct",
    "incorrect",
    "correct_refusal",
    "wrong_refusal",
    "missed_refusal",
}

PENDING = "TO_REVIEW"


def ask_api(question: str) -> dict:
    """Send one question to the policy Q&A API."""

    payload = json.dumps({"question": question}).encode("utf-8")

    request = Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def normalize(text: str) -> str:
    """Normalize text the way the contract's quote check does.

    Markdown symbols (**, #, -) and extra whitespace are ignored.
    """

    text = re.sub(r"[*#_]", "", text)
    text = re.sub(r"(^|\s)-\s", " ", text)
    return " ".join(text.split())


def policy_sections(doc_id: str) -> dict[str, str] | None:
    """Return {section_number: normalized_text} for a policy file."""

    path = POLICY_DIR / f"{doc_id}.md"

    if not path.is_file():
        return None

    sections: dict[str, list[str]] = {}
    current = None

    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^##\s+(\d+)\.\s", line)

        if match:
            current = match.group(1)
            sections[current] = []

        if current is not None:
            sections[current].append(line)

    return {
        number: normalize("\n".join(lines))
        for number, lines in sections.items()
    }


def check_contract(response: dict, question: str) -> list[str]:
    """Return a list of contract violations in an API response."""

    problems = []

    if response.get("question") != question:
        problems.append("question not echoed exactly")

    answered = response.get("answered")
    citations = response.get("citations")

    if not isinstance(answered, bool):
        problems.append("answered is not a boolean")

    if not isinstance(response.get("answer"), str):
        problems.append("answer is not a string")

    if not isinstance(citations, list):
        return problems + ["citations is not a list"]

    if answered is True and not citations:
        problems.append("answered=true but no citations")

    if answered is False and citations:
        problems.append("answered=false but citations not empty")

    for citation in citations:
        doc_id = citation.get("doc_id")
        section = citation.get("section")
        quote = citation.get("quote", "")
        reference = f"{doc_id}#{section}"

        sections = policy_sections(str(doc_id))

        if sections is None:
            problems.append(f"{reference}: unknown doc_id")
            continue

        if not isinstance(section, str) or section not in sections:
            problems.append(f"{reference}: section not found")
            continue

        if normalize(quote) not in sections[section]:
            problems.append(f"{reference}: quote not found word for word")

    return problems


def format_citations(citations: list[dict]) -> str:
    """Convert citations into the required doc_id#section;... format."""

    references = []

    for citation in citations:
        reference = f"{citation['doc_id']}#{citation['section']}"

        if reference not in references:
            references.append(reference)

    return ";".join(references)


def load_reviews() -> dict[str, dict]:
    """Load the manual review of each answer, keyed by question id."""

    if not REVIEW_FILE.is_file():
        return {}

    with REVIEW_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        return {row["id"]: row for row in csv.DictReader(file)}


def judge(question_id: str, answer: str, reviews: dict) -> tuple[str, str]:
    """Look up the human judgement for this exact answer."""

    review = reviews.get(question_id)

    if review is None:
        return PENDING, "Not yet manually reviewed."

    if review["reviewed_answer"].strip() != answer.strip():
        return PENDING, (
            "Answer changed since the last manual review; re-review needed."
        )

    if review["outcome"] not in VALID_OUTCOMES:
        raise ValueError(
            f"review.csv id {question_id}: invalid outcome "
            f"{review['outcome']!r}"
        )

    return review["outcome"], review["notes"]


def evaluate_question(question_id: str, question: str, reviews: dict) -> dict:
    """Query the API and build one results.csv row."""

    row = {
        "id": question_id,
        "question": question,
        "answered": "",
        "answer": "",
        "citations": "",
    }

    try:
        response = ask_api(question)

    except HTTPError as error:
        return row | {
            "outcome": "incorrect",
            "notes": f"API returned HTTP {error.code}.",
        }

    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        return row | {
            "outcome": "incorrect",
            "notes": f"Request failed: {error}",
        }

    problems = check_contract(response, question)
    answer = response.get("answer", "")
    citations = response.get("citations") or []

    row |= {
        "answered": str(response.get("answered")).lower(),
        "answer": answer,
        "citations": format_citations(citations),
    }

    outcome, notes = judge(question_id, answer, reviews)

    if problems:
        notes = (notes + " " if notes else "") + (
            "Automatic contract check failed: " + "; ".join(problems) + "."
        )

        if outcome in ("correct", "correct_refusal"):
            outcome = PENDING

    return row | {"outcome": outcome, "notes": notes}


def apply_reviews(reviews: dict) -> list[dict]:
    """Re-grade the existing results.csv from review.csv without the API.

    LLM output can vary between runs, so re-querying after a review may
    produce reworded answers that no longer match what was reviewed. This
    mode keeps the answers that were actually reviewed.
    """

    with RESULTS_FILE.open("r", encoding="utf-8", newline="") as file:
        results = list(csv.DictReader(file))

    for result in results:
        if "Automatic contract check failed" in result["notes"]:
            # Keep contract failures visible; they need a fresh run.
            continue

        result["outcome"], result["notes"] = judge(
            result["id"], result["answer"], reviews
        )

    return results


def main():
    """Run the evaluation and write the results CSV."""

    reviews = load_reviews()

    if "--apply-reviews" in sys.argv[1:]:
        results = apply_reviews(reviews)
    else:
        results = run_questions(reviews)

    write_results(results)


def run_questions(reviews: dict) -> list[dict]:
    """Ask every test question through the API."""

    with QUESTIONS_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        questions = list(csv.DictReader(file))

    results = []

    for item in questions:
        print(f"Q{item['id']}: {item['question']}")

        result = evaluate_question(item["id"], item["question"], reviews)
        results.append(result)

        print(f"  answered={result['answered']} outcome={result['outcome']}")
        print(f"  answer: {result['answer']}")
        print(f"  citations: {result['citations']}")
        print()

    return results


def write_results(results: list[dict]) -> None:
    """Write results.csv and print summary counts."""

    with RESULTS_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    counts: dict[str, int] = {}

    for result in results:
        counts[result["outcome"]] = counts.get(result["outcome"], 0) + 1

    print("Summary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    if PENDING in counts:
        print(
            f"{counts[PENDING]} answer(s) need manual review. Judge them "
            f"against the policies, record the outcome in {REVIEW_FILE.name}, "
            "then re-run."
        )

    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
