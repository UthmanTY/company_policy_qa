from company_policy_qa.ingestion import load_policy_documents
from company_policy_qa.chunking import create_chunks
from company_policy_qa.retrieval import (
    load_embedding_model,
    generate_embeddings,
    search_chunks,
)


documents = load_policy_documents()
chunks = create_chunks(documents)

model = load_embedding_model()
embeddings = generate_embeddings(model, chunks)

question = "What is the vesting schedule for employee stock options?"

results = search_chunks(
    model,
    question,
    chunks,
    embeddings,
    top_k=3,
)

if not results:
    print("\nNo sufficiently relevant policy sections found.")
else:
    for result in results:
        print(
            f"{result['doc_id']} | "
            f"Section {result['section']} | "
            f"Score: {result['score']:.4f}"
        )
