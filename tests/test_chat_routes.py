"""Route tests for POST /api/v1/chat."""

from __future__ import annotations

import pytest

from rag_app.core.errors import LLMProviderError, LLMTimeoutError


def test_chat_returns_llm_reply(client, fake_llm):
    fake_llm.reply = "Hello, how can I help?"

    response = client.post("/api/v1/chat", json={"message": "Hi"})

    assert response.status_code == 200
    assert response.json() == {"reply": "Hello, how can I help?"}
    assert len(fake_llm.calls) == 1
    call = fake_llm.calls[0]
    assert call.user_prompt == "Hi"
    assert call.system_prompt == "You are a helpful, concise AI assistant."


def test_chat_timeout_maps_to_504(client, fake_llm):
    fake_llm.error = LLMTimeoutError("LLM request timed out.")

    response = client.post("/api/v1/chat", json={"message": "Hi"})

    assert response.status_code == 504
    assert response.json()["detail"] == "LLM request timed out."
    assert len(fake_llm.calls) == 1


def test_chat_provider_error_maps_to_502(client, fake_llm):
    fake_llm.error = LLMProviderError("LLM provider error: upstream failure")

    response = client.post("/api/v1/chat", json={"message": "Hi"})

    assert response.status_code == 502
    assert response.json()["detail"] == "LLM provider error: upstream failure"


def test_chat_unexpected_exception_returns_500_without_leaking_details(
    client, fake_llm
):
    fake_llm.error = ValueError("super-secret-internal-stack-detail")

    response = client.post("/api/v1/chat", json={"message": "Hi"})

    assert response.status_code == 500
    assert "super-secret-internal-stack-detail" not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": ""},
        {"message": "x" * 4001},
        {"message": None},
        {"message": 123},
        {"unexpected": "field"},
    ],
)
def test_chat_rejects_invalid_payloads(client, fake_llm, payload):
    response = client.post("/api/v1/chat", json=payload)

    assert response.status_code == 422
    assert fake_llm.calls == []


@pytest.mark.parametrize("message", ["a", "x" * 4000])
def test_chat_accepts_message_length_boundaries(client, fake_llm, message):
    fake_llm.reply = "ok"

    response = client.post("/api/v1/chat", json={"message": message})

    assert response.status_code == 200
    assert response.json() == {"reply": "ok"}
    assert fake_llm.calls[0].user_prompt == message


def test_chat_requires_json_body(client, fake_llm):
    response = client.post("/api/v1/chat", content="not json")

    assert response.status_code == 422
    assert fake_llm.calls == []
