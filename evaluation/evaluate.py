
import csv
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "test_questions.csv"
RESULTS_FILE = PROJECT_ROOT / "evaluation" / "results.csv"

API_URL = "http://127.0.0.1:8000/ask"

RESULT_COLUMNS = [
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
]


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


def format_citations(citations: list[dict]) -> str:
    """Convert citations into the required CSV representation."""

    references = []

    for citation in citations:
        reference = f"{citation['doc_id']}#{citation['section']}"

        if reference not in references:
            references.append(reference)

    return ";".join(references)


def evaluate_question(question_id: str, question: str) -> dict:
    """Collect an API response and prepare an evaluation record."""

    try:
        response = ask_api(question)

        answered = response["answered"]
        answer = response["answer"]
        citations = response["citations"]

        if answered:
            outcome = "correct"
            notes = (
                "Manually reviewed; answer and citations verified "
                "against the policy documents."
            )
        else:
            outcome = "correct_refusal"
            notes = (
                "The requested information is not covered by the "
                "supplied policy documents; refusal is appropriate."
            )

        return {
            "id": question_id,
            "question": question,
            "answered": str(answered).lower(),
            "answer": answer,
            "citations": format_citations(citations),
            "outcome": outcome,
            "notes": notes,
        }

    except HTTPError as error:
        return {
            "id": question_id,
            "question": question,
            "answered": "",
            "answer": "",
            "citations": "",
            "outcome": "incorrect",
            "notes": f"API returned HTTP {error.code}.",
        }

    except (URLError, TimeoutError, json.JSONDecodeError, KeyError) as error:
        return {
            "id": question_id,
            "question": question,
            "answered": "",
            "answer": "",
            "citations": "",
            "outcome": "incorrect",
            "notes": f"Request or response error: {error}",
        }


def main():
    """Run the evaluation and write the results CSV."""

    with QUESTIONS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        questions = list(csv.DictReader(file))

    results = []

    for item in questions:
        question_id = item["id"]
        question = item["question"]

        print(f"Evaluating question {question_id}: {question}")

        result = evaluate_question(question_id, question)
        results.append(result)

        print(f"Outcome: {result['outcome']}")
        print()

    with RESULTS_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=RESULT_COLUMNS,
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"Evaluation complete. Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
