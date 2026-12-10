
import csv
from pathlib import Path

from company_policy_qa.ingestion import load_policy_documents
from company_policy_qa.chunking import create_chunks
from company_policy_qa.retrieval import (
    load_embedding_model,
    generate_embeddings,
    search_chunks,
)


# Load the evaluation questions.
evaluation_file = Path("evaluation/test_questions.csv")

with evaluation_file.open(
    mode="r",
    encoding="utf-8-sig",
    newline="",
) as file:
    reader = csv.DictReader(file)

    if not {"id", "question"}.issubset(reader.fieldnames or []):
        raise ValueError(
            "The CSV must contain 'id' and 'question' columns."
        )

    questions = list(reader)


# Load and prepare policy documents.
documents = load_policy_documents()
chunks = create_chunks(documents)

# Load the embedding model and generate policy embeddings.
model = load_embedding_model()
embeddings = generate_embeddings(model, chunks)


print(f"\nEvaluation questions: {len(questions)}")
print(f"Policy chunks: {len(chunks)}")
print("\nRETRIEVAL EVALUATION")
print("=" * 80)


for item in questions:
    question_id = item["id"]
    question = item["question"]

    # Use a zero threshold so we can inspect even low scores.
    results = search_chunks(
        model,
        question,
        chunks,
        embeddings,
        top_k=10,
        min_score=0.0,
    )

    print(f"\nID: {question_id}")
    print(f"Question: {question}")

    if not results:
        print("No results found.")
        continue

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result['doc_id']} | "
            f"Section {result['section']} | "
            f"Score: {result['score']:.4f}"
        )

    print("-" * 80)
