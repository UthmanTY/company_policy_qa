import pytest

from unittest.mock import Mock

from company_policy_qa.generation import generate_answer


def test_empty_retrieval_returns_refusal():
    client = Mock()

    result = generate_answer(
        client,
        "What is the company pension contribution?",
        [],
    )

    assert result["answered"] is False
    assert result["citations"] == []
    assert "do not contain information" in result["answer"]

    client.models.generate_content.assert_not_called()


def test_low_retrieval_score_returns_refusal():
    client = Mock()

    retrieved_chunks = [
        {
            "doc_id": "01_annual_leave_policy",
            "section": "5",
            "text": "Annual leave carryover information.",
            "score": 0.25,
        }
    ]

    result = generate_answer(
        client,
        "What is the company pension contribution?",
        retrieved_chunks,
    )

    assert result["answered"] is False
    assert result["citations"] == []

    client.models.generate_content.assert_not_called()


def _chunks():
    return [
        {
            "doc_id": "01_annual_leave_policy",
            "section": "5",
            "text": "Up to **5 unused days** may be carried over.",
            "score": 0.8,
        }
    ]


def _response(text):
    response = Mock()
    response.text = text
    return response


VALID_OUTPUT = (
    '{"answered": true, "answer": "Up to 5 days.", "citations": '
    '[{"doc_id": "01_annual_leave_policy", "section": "5", '
    '"quote": "Up to 5 unused days may be carried over."}]}'
)

INVALID_OUTPUT = (
    '{"answered": true, "answer": "Up to 10 days.", "citations": '
    '[{"doc_id": "01_annual_leave_policy", "section": "5", '
    '"quote": "Up to 10 unused days."}]}'
)


def test_invalid_output_is_retried_once(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    client = Mock()
    client.models.generate_content.side_effect = [
        _response(INVALID_OUTPUT),
        _response(VALID_OUTPUT),
    ]

    result = generate_answer(client, "How many days carry over?", _chunks())

    assert result["answered"] is True
    assert client.models.generate_content.call_count == 2


def test_repeated_invalid_output_raises(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    client = Mock()
    client.models.generate_content.return_value = _response("not json")

    with pytest.raises(ValueError, match=r"after 2 attempt\(s\)"):
        generate_answer(client, "How many days carry over?", _chunks())

    assert client.models.generate_content.call_count == 2


def test_slow_first_attempt_skips_validation_retry(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "test-model")

    from company_policy_qa import generation

    # First reading is the start time; later readings are 20 s later.
    clock = iter([0.0, 20.0, 20.0])
    monkeypatch.setattr(generation.time, "monotonic", lambda: next(clock))

    client = Mock()
    client.models.generate_content.return_value = _response(INVALID_OUTPUT)

    with pytest.raises(ValueError, match=r"after 1 attempt\(s\)"):
        generate_answer(client, "How many days carry over?", _chunks())

    assert client.models.generate_content.call_count == 1


def test_gemini_client_retries_temporary_errors(monkeypatch):
    from company_policy_qa import generation

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return Mock()

    monkeypatch.setattr(generation.genai, "Client", fake_client)

    generation.create_gemini_client()

    options = captured["http_options"]
    assert options.timeout == generation.GEMINI_TIMEOUT_MS
    assert options.retry_options.attempts == 3
    assert 503 in options.retry_options.http_status_codes
    assert 429 in options.retry_options.http_status_codes
    # Permanent errors such as an invalid key must not be retried.
    assert 400 not in options.retry_options.http_status_codes
    assert 403 not in options.retry_options.http_status_codes


def test_worst_case_fits_in_60_seconds():
    from company_policy_qa import generation as g

    attempts = g.GEMINI_RETRY_ATTEMPTS
    timeout_s = g.GEMINI_TIMEOUT_MS / 1000
    # Waits between tries: min(initial * base**n, max_delay) + jitter.
    waits = sum(min(1.0 * 2.0**n, 4.0) + 1.0 for n in range(attempts - 1))
    one_generation = attempts * timeout_s + waits

    worst_case = g.VALIDATION_RETRY_CUTOFF_SECONDS + one_generation

    assert one_generation < 60
    assert worst_case < 55  # leave headroom for retrieval and the network
