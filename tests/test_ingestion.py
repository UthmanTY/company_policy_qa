from company_policy_qa.ingestion import load_policy_documents


def test_load_policy_documents():
    documents = load_policy_documents()

    assert len(documents) == 10

    filenames = [document["filename"] for document in documents]

    assert len(filenames) == len(set(filenames))

    for document in documents:
        assert document["filename"].endswith(".md")
        assert document["content"].strip()
