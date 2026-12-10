import json
import os
import re

from dotenv import load_dotenv
from google import genai
from google.genai import types

MIN_RETRIEVAL_SCORE = 0.40


load_dotenv()



def create_gemini_client():
    """Create and return a Gemini API client with a timeout."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY was not found.")

    http_options = types.HttpOptions(
        timeout=30_000,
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
        return {
            "answered": False,
            "answer": "The available company policies do not contain information to answer this question.",
            "citations": [],
        }

    best_score = retrieved_chunks[0].get("score")

    if best_score is None:
        raise ValueError("Retrieved chunks must contain similarity scores.")

    if best_score < MIN_RETRIEVAL_SCORE:
        return {
            "answered": False,
            "answer": "The available company policies do not contain information to answer this question.",
            "citations": [],
        }
    if not retrieved_chunks:
        return {
            "answered": False,
            "answer": "The available company policies do not contain information to answer this question.",
            "citations": [],
        }

    model_name = os.getenv("GEMINI_MODEL")

    if not model_name:
        raise ValueError("GEMINI_MODEL was not found.")

    policy_context = ""

    for chunk in retrieved_chunks:
        policy_context += (
            f"\nDocument: {chunk['doc_id']}\n"
            f"Section: {chunk['section']}\n"
            f"Policy text:\n{chunk['text']}\n"
        )

    prompt = f"""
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
6. Only cite documents and sections provided in the context.
7. Keep the answer clear and concise, but include all important
   actions, deadlines, conditions, and exceptions relevant to the question.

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
    "answer": "The available company policies do not contain information to answer this question.",
    "citations": []
}}

EMPLOYEE QUESTION:
{question}

RETRIEVED POLICY CONTEXT:
{policy_context}
"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
        ),
    )

    result = json.loads(response.text)

    if not isinstance(result, dict):
        raise ValueError("Gemini returned an invalid response.")

    if not isinstance(result.get("answered"), bool):
        raise ValueError("Gemini returned an invalid answered value.")

    if not isinstance(result.get("answer"), str):
        raise ValueError("Gemini returned an invalid answer.")

    if not isinstance(result.get("citations"), list):
        raise ValueError("Gemini returned invalid citations.")

    print("Gemini generated result:")
    print(json.dumps(result, indent=4))

    return validate_citations(result, retrieved_chunks)