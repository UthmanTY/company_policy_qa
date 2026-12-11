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


def test_model_refusal_uses_fixed_text(client, monkeypatch):
    monkeypatch.setattr(api, "search_chunks", lambda *a, **k: [])
    monkeypatch.setattr(
        api,
        "generate_answer",
        lambda *a, **k: {
            "answered": False,
            "answer": "Not covered, but it is probably 5%.",
            "citations": [],
        },
    )

    response = client.post("/ask", json={"question": "Pension rate?"})

    assert response.status_code == 200
    assert response.json() == {
        "question": "Pension rate?",
        "answered": False,
        "answer": api.REFUSAL_ANSWER,
        "citations": [],
    }


def test_unexpected_error_returns_json_500():
    @api.app.get("/_test_crash")
    async def crash():
        raise RuntimeError("Simulated unexpected failure.")

    try:
        # Not used as a context manager, so the lifespan (model loading)
        # does not run.
        test_client = TestClient(api.app, raise_server_exceptions=False)
        response = test_client.get("/_test_crash")
    finally:
        api.app.router.routes = [
            route
            for route in api.app.router.routes
            if getattr(route, "path", None) != "/_test_crash"
        ]

    assert response.status_code == 500
    assert response.json() == {"error": "An internal error occurred."}
