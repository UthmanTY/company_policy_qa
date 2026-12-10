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
