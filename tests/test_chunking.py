from company_policy_qa.ingestion import load_policy_documents
from company_policy_qa.chunking import create_chunks


def test_create_chunks():
    documents = load_policy_documents()

    chunks = create_chunks(documents)

    assert len(chunks) == 48

    for chunk in chunks:
        assert chunk["doc_id"]
        assert chunk["section"]
        assert chunk["text"].strip()

    annual_leave_chunks = [
        chunk for chunk in chunks
        if chunk["doc_id"] == "01_annual_leave_policy"
    ]

    assert len(annual_leave_chunks) == 6

    assert any(
        chunk["section"] == "5"
        for chunk in annual_leave_chunks
    )
