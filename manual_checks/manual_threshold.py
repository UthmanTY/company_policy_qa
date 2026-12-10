
from company_policy_qa.ingestion import load_policy_documents
from company_policy_qa.chunking import create_chunks
from company_policy_qa.retrieval import (
    load_embedding_model,
    generate_embeddings,
    search_chunks,
)
from company_policy_qa.generation import (
    create_gemini_client,
    generate_answer,
)


documents = load_policy_documents()
chunks = create_chunks(documents)

model = load_embedding_model()
embeddings = generate_embeddings(model, chunks)

client = create_gemini_client()

questions = [
    "I lost my work laptop. What should I do?"
]

for question in questions:
    retrieved_chunks = search_chunks(
        model,
        question,
        chunks,
        embeddings,
        top_k=3,
        min_score=0.0,
    )

    print("\nRetrieved policy sections:")

    for chunk in retrieved_chunks:
        print(f"\nDocument: {chunk['doc_id']}")
        print(f"Section: {chunk['section']}")
        print(f"Score: {chunk['score']}")
        print(f"Text:\n{chunk['text']}")

    result = generate_answer(
        client,
        question,
        retrieved_chunks,
    )

    print("\nQuestion:", question)
    print("Answered:", result["answered"])
    print("Answer:", result["answer"])
    print("Citations:", result["citations"])
    print("-" * 70)
