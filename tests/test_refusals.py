import pytest

from unittest.mock import Mock

from company_policy_qa.generation import generate_answer


def test_empty_retrieval_returns_refusal():
    client = Mock()

    result = generate_answer(
        client,
        "What is the company pension contribution?",
        [],
    )

    assert result["answered"] is False
    assert result["citations"] == []
    assert "do not contain information" in result["answer"]

    client.models.generate_content.assert_not_called()


def test_low_retrieval_score_returns_refusal():
    client = Mock()

    retrieved_chunks = [
        {
            "doc_id": "01_annual_leave_policy",
            "section": "5",
            "text": "Annual leave carryover information.",
            "score": 0.25,
        }
    ]

    result = generate_answer(
        client,
        "What is the company pension contribution?",
        retrieved_chunks,
    )

    assert result["answered"] is False
    assert result["citations"] == []

    client.models.generate_content.assert_not_called()


def _chunks():
    return [
        {
            "doc_id": "01_annual_leave_policy",
            "section": "5",
            "text": "Up to **5 unused days** may be carried over.",
            "score": 0.8,
        }
    ]


def _response(text):
    response = Mock()
    response.text = text
    return response


VALID_OUTPUT = (
    '{"answered": true, "answer": "Up to 5 days.", "citations": '
    '[{"doc_id": "01_annual_leave_policy", "section": "5", '
    '"quote": "Up to 5 unused days may be carried over."}]}'
)

INVALID_OUTPUT = (
    '{"answered": true, "answer": "Up to 10 days.", "citations": '
    '[{"doc_id": "01_annual_leave_policy", "section": "5", '
    '"quote": "Up to 10 unused days."}]}'
)


def test_invalid_output_is_retried_once(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    client = Mock()
    client.models.generate_content.side_effect = [
        _response(INVALID_OUTPUT),
        _response(VALID_OUTPUT),
    ]

    result = generate_answer(client, "How many days carry over?", _chunks())

    assert result["answered"] is True
    assert client.models.generate_content.call_count == 2


def test_repeated_invalid_output_raises(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    client = Mock()
    client.models.generate_content.return_value = _response("not json")

    with pytest.raises(ValueError, match="after 2 attempts"):
        generate_answer(client, "How many days carry over?", _chunks())

    assert client.models.generate_content.call_count == 2
