import pytest

from fastapi.testclient import TestClient

from company_policy_qa import api


@pytest.fixture
def client():
    # Provide mock application state without running lifespan startup.
    api.app.state.embedding_model = object()
    api.app.state.chunks = []
    api.app.state.chunk_embeddings = object()
    api.app.state.gemini_client = object()

    return TestClient(api.app)


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_endpoint_returns_answer(client, monkeypatch):
    retrieved_chunks = [
        {
            "doc_id": "01_annual_leave_policy",
            "section": "3",
            "text": "Full-time employees receive 20 working days.",
        }
    ]

    expected_result = {
        "answered": True,
        "answer": "Full-time employees receive 20 working days.",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "3",
                "quote": "Full-time employees receive 20 working days.",
            }
        ],
    }

    monkeypatch.setattr(
        api,
        "search_chunks",
        lambda *args, **kwargs: retrieved_chunks,
    )

    monkeypatch.setattr(
        api,
        "generate_answer",
        lambda *args, **kwargs: expected_result,
    )

    response = client.post(
        "/ask",
        json={
            "question": "How many days of annual leave do I get?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answered"] is True
    assert data["answer"] == expected_result["answer"]
    assert data["citations"] == expected_result["citations"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 1001},
    ],
)
def test_invalid_questions_return_422(client, payload):
    response = client.post("/ask", json=payload)

    assert response.status_code == 422
    assert "error" in response.json()


def test_internal_error_returns_500(client, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Simulated processing failure.")

    monkeypatch.setattr(api, "search_chunks", raise_error)

    response = client.post(
        "/ask",
        json={"question": "How many days of annual leave do I get?"},
    )

    assert response.status_code == 500
    assert response.json() == {
        "error": (
            "An internal error occurred while "
            "processing the question."
        )
    }
