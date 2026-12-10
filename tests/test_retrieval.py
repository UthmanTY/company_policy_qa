from company_policy_qa.ingestion import load_policy_documents
from company_policy_qa.chunking import create_chunks
from company_policy_qa.retrieval import (
    load_embedding_model,
    generate_embeddings,
    search_chunks,
)


def test_search_chunks():
    documents = load_policy_documents()
    chunks = create_chunks(documents)

    model = load_embedding_model()
    embeddings = generate_embeddings(model, chunks)

    question = "How many unused leave days can I carry over?"

    results = search_chunks(
        model,
        question,
        chunks,
        embeddings,
        top_k=3,
    )

    assert len(results) == 3

    assert results[0]["doc_id"] == "01_annual_leave_policy"
    assert results[0]["section"] == "5"

    for result in results:
        assert "score" in result
        assert isinstance(result["score"], float)
        assert result["text"].strip()
