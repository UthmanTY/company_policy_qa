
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
    "What percentage of my salary does the company contribute to my pension?",
    "Can I bring my dog to the office?",
    "What is the vesting schedule for employee stock options?",
]

for question in questions:
    retrieved_chunks = search_chunks(
        model,
        question,
        chunks,
        embeddings,
        top_k=3,
    )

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
