
import pytest

from company_policy_qa.generation import validate_citations


@pytest.fixture
def retrieved_chunks():
    return [
        {
            "doc_id": "01_annual_leave_policy",
            "section": "5",
            "text": (
                "Up to 5 unused days may be carried over "
                "into the next calendar year."
            ),
        }
    ]


def test_valid_citation_is_accepted(retrieved_chunks):
    result = {
        "answered": True,
        "answer": "You can carry over up to 5 unused days.",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "5",
                "quote": (
                    "Up to 5 unused days may be carried over "
                    "into the next calendar year."
                ),
            }
        ],
    }

    validated_result = validate_citations(result, retrieved_chunks)

    assert validated_result == result


def test_unretrieved_section_is_rejected(retrieved_chunks):
    result = {
        "answered": True,
        "answer": "You can carry over up to 5 days.",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "3",
                "quote": "Up to 5 unused days may be carried over.",
            }
        ],
    }

    with pytest.raises(ValueError, match="not retrieved"):
        validate_citations(result, retrieved_chunks)


def test_fabricated_quote_is_rejected(retrieved_chunks):
    result = {
        "answered": True,
        "answer": "You can carry over 10 days.",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "5",
                "quote": "Employees can carry over 10 unused days.",
            }
        ],
    }

    with pytest.raises(ValueError, match="does not match"):
        validate_citations(result, retrieved_chunks)


def test_unanswered_response_cannot_have_citations(retrieved_chunks):
    result = {
        "answered": False,
        "answer": "The policies do not contain this information.",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "5",
                "quote": "Up to 5 unused days may be carried over.",
            }
        ],
    }

    with pytest.raises(ValueError, match="must not contain citations"):
        validate_citations(result, retrieved_chunks)


@pytest.mark.parametrize("section", [5, "5.", " 5 "])
def test_section_is_normalized_to_string(retrieved_chunks, section):
    result = {
        "answered": True,
        "answer": "You can carry over up to 5 unused days.",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": section,
                "quote": "Up to 5 unused days may be carried over",
            }
        ],
    }

    validated_result = validate_citations(result, retrieved_chunks)

    assert validated_result["citations"][0]["section"] == "5"
