import json
import logging
import os
import re

from dotenv import load_dotenv
from google import genai
from google.genai import types

MIN_RETRIEVAL_SCORE = 0.40

# Total generation attempts per question. A second attempt is made only when
# the model's output is malformed or fails citation validation.
MAX_GENERATION_ATTEMPTS = 2

REFUSAL_ANSWER = (
    "The available company policies do not contain information "
    "to answer this question."
)

logger = logging.getLogger(__name__)

load_dotenv()


def create_gemini_client():
    """Create and return a Gemini API client with a timeout."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY was not found.")

    http_options = types.HttpOptions(
        # Two attempts must fit inside the 60-second request limit.
        timeout=25_000,
        retry_options=types.HttpRetryOptions(
            attempts=1,
        ),
    )

    return genai.Client(
        api_key=api_key,
        http_options=http_options,
    )


def normalize_text(text: str) -> str:
    """Normalize text for citation comparison."""

    # Remove Markdown bold and italic markers.
    text = re.sub(r"(\*\*|__|\*|_)", "", text)

    # Normalize whitespace.
    text = " ".join(text.split())

    return text


def validate_citations(result: dict, retrieved_chunks: list[dict]) -> dict:
    """Validate citations against the retrieved policy chunks."""

    if result["answered"] is False:
        if result["citations"]:
            raise ValueError(
                "An unanswered response must not contain citations."
            )

        return result

    if not result["citations"]:
        raise ValueError(
            "An answered response must contain at least one citation."
        )

    for citation in result["citations"]:
        if not isinstance(citation, dict):
            raise ValueError("Each citation must be an object.")

        # The model sometimes returns the section as a number (4) or with a
        # trailing dot ("4."). The contract requires a plain string ("4").
        citation["section"] = str(citation.get("section", "")).strip().rstrip(".")

        matching_chunk = next(
            (
                chunk
                for chunk in retrieved_chunks
                if chunk["doc_id"] == citation.get("doc_id")
                and chunk["section"] == citation.get("section")
            ),
            None,
        )

        if matching_chunk is None:
            raise ValueError(
                "Citation references a document or section "
                "that was not retrieved."
            )

        quote = citation.get("quote")

        if not isinstance(quote, str) or not quote.strip():
            raise ValueError("Citation quote must be a non-empty string.")

        normalized_quote = normalize_text(quote)
        normalized_policy_text = normalize_text(matching_chunk["text"])

        if normalized_quote not in normalized_policy_text:
            raise ValueError(
                "Citation quote does not match the policy text."
            )

    return result


def generate_answer(
    client,
    question: str,
    retrieved_chunks: list[dict],
) -> dict:
    """Generate an answer using retrieved policy sections."""

    if not retrieved_chunks:
        return refusal()

    best_score = retrieved_chunks[0].get("score")

    if best_score is None:
        raise ValueError("Retrieved chunks must contain similarity scores.")

    if best_score < MIN_RETRIEVAL_SCORE:
        return refusal()

    model_name = os.getenv("GEMINI_MODEL")

    if not model_name:
        raise ValueError("GEMINI_MODEL was not found.")

    prompt = build_prompt(question, retrieved_chunks)

    last_error = None

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    # Low randomness keeps answers repeatable between runs.
                    temperature=0.0,
                ),
            )

            result = parse_model_output(response.text)
            logger.debug("Gemini generated result: %s", result)

            return validate_citations(result, retrieved_chunks)

        except (ValueError, json.JSONDecodeError) as error:
            # json.JSONDecodeError is a ValueError subclass; listed for clarity.
            last_error = error
            logger.warning(
                "Generation attempt %d failed validation: %s",
                attempt,
                error,
            )

    raise ValueError(
        f"Model output failed validation after "
        f"{MAX_GENERATION_ATTEMPTS} attempts: {last_error}"
    )


def refusal() -> dict:
    """Return the standard refusal response."""

    return {
        "answered": False,
        "answer": REFUSAL_ANSWER,
        "citations": [],
    }


def parse_model_output(text: str | None) -> dict:
    """Parse and type-check the model's JSON output."""

    if not text:
        raise ValueError("Gemini returned an empty response.")

    result = json.loads(text)

    if not isinstance(result, dict):
        raise ValueError("Gemini returned an invalid response.")

    if not isinstance(result.get("answered"), bool):
        raise ValueError("Gemini returned an invalid answered value.")

    if not isinstance(result.get("answer"), str):
        raise ValueError("Gemini returned an invalid answer.")

    if not isinstance(result.get("citations"), list):
        raise ValueError("Gemini returned invalid citations.")

    return result


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """Build the grounded-answer prompt from the retrieved sections."""

    policy_context = ""

    for chunk in retrieved_chunks:
        policy_context += (
            f"\nDocument: {chunk['doc_id']}\n"
            f"Section: {chunk['section']}\n"
            f"Policy text:\n{chunk['text']}\n"
        )

    return f"""
You are a company policy question-answering assistant.

Answer the employee's question using ONLY the policy text
provided below.

Rules:
1. Do not use outside knowledge.
2. Do not invent or assume policy details.
3. If the policy text does not contain enough information,
   return answered as false.
4. Every factual statement must be supported by a citation.
5. Citation quotes must be copied exactly from the policy text.
   Each quote must be one continuous passage from a single section.
   Do not join separate bullet points into one quote; use a separate
   citation for each bullet instead.
6. Only cite documents and sections provided in the context. The
   section must be the section number as a string, for example "4".
7. Cite only the text your answer relies on, not every section provided.
8. Keep the answer clear and concise, but include all important
   actions, deadlines, conditions, and exceptions relevant to the question.
9. If the question gives specific figures (amounts, dates, durations),
   apply the policy to them and state the resulting value explicitly,
   for example the amount owed or whether a limit is exceeded.

Return valid JSON with this exact structure:

{{
    "answered": true,
    "answer": "Your answer here.",
    "citations": [
        {{
            "doc_id": "document identifier",
            "section": "section number",
            "quote": "Exact quotation from the policy"
        }}
    ]
}}

For an unsupported question, return:

{{
    "answered": false,
    "answer": "{REFUSAL_ANSWER}",
    "citations": []
}}

EMPLOYEE QUESTION:
{question}

RETRIEVED POLICY CONTEXT:
{policy_context}
"""
