import numpy as np
from sentence_transformers import SentenceTransformer


def load_embedding_model():
    """Load the pretrained sentence embedding model."""

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return model


def generate_embeddings(model, chunks: list[dict]):
    """Generate embeddings for policy chunks."""

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return embeddings



def search_chunks(
    model,
    question: str,
    chunks: list[dict],
    chunk_embeddings: np.ndarray,
    top_k: int = 3,
    min_score: float = 0.0,
) -> list[dict]:
    """Retrieve relevant policy chunks for a question."""

    question_embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    similarity_scores = chunk_embeddings @ question_embedding

    # Sort chunk indexes by similarity, highest first.
    top_indices = np.argsort(similarity_scores)[::-1]

    results = []

    for index in top_indices:
        score = float(similarity_scores[index])

        # Ignore chunks below the minimum similarity threshold.
        if score < min_score:
            break

        result = chunks[index].copy()
        result["score"] = score

        results.append(result)

        if len(results) == top_k:
            break

    return results
