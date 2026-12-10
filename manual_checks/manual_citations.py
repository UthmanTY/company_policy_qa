
from company_policy_qa.generation import validate_citations


retrieved_chunks = [
    {
        "doc_id": "01_annual_leave_policy",
        "section": "5",
        "text": (
            "Up to **5 unused days** may be carried over "
            "into the next calendar year."
        ),
    }
]


# Test 1: Valid citation
valid_result = {
    "answered": True,
    "answer": "You can carry over up to 5 unused days.",
    "citations": [
        {
            "doc_id": "01_annual_leave_policy",
            "section": "5",
            "quote": (
                "Up to **5 unused days** may be carried over "
                "into the next calendar year."
            ),
        }
    ],
}

print("Valid citation test:")
print(validate_citations(valid_result, retrieved_chunks))


# Test 2: Invalid quotation
invalid_result = {
    "answered": True,
    "answer": "You can carry over up to 10 unused days.",
    "citations": [
        {
            "doc_id": "01_annual_leave_policy",
            "section": "5",
            "quote": "Up to 10 unused days may be carried over.",
        }
    ],
}

print("\nInvalid citation test:")

try:
    validate_citations(invalid_result, retrieved_chunks)
except ValueError as error:
    print("Validation correctly rejected citation:", error)
