"""Route tests for /api/v1/documents endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from rag_app.core.config import Settings, settings
from rag_app.core.errors import LLMProviderError, LLMTimeoutError
from rag_app.models.document import Document
from rag_app.services.document import CONTEXT_LIMIT_DETAIL


def test_register_document_returns_created_document_and_persists_it(client, db_session):
    payload = {
        "title": "Service Agreement",
        "content": "The monthly fee is 500 USD.",
    }

    response = client.post("/api/v1/documents", json=payload)

    assert response.status_code == 201
    body = response.json()
    assert isinstance(body["id"], int)
    assert body["title"] == "Service Agreement"
    assert body["content"] == "The monthly fee is 500 USD."

    stored = db_session.query(Document).filter(Document.id == body["id"]).one()
    assert stored.title == "Service Agreement"
    assert stored.content == "The monthly fee is 500 USD."

    fetched = client.get(f"/api/v1/documents/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json() == body


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"title": "Only title"},
        {"content": "Only content"},
        {"title": "", "content": "body"},
        {"title": "   ", "content": "body"},
        {"title": "t" * 201, "content": "body"},
        {"title": "title", "content": ""},
        {"title": "title", "content": "   "},
        {"title": 123, "content": "body"},
    ],
)
def test_register_document_rejects_invalid_payloads(client, db_session, payload):
    response = client.post("/api/v1/documents", json=payload)

    assert response.status_code == 422
    assert db_session.query(Document).count() == 0


def test_register_document_strips_whitespace(client):
    response = client.post(
        "/api/v1/documents",
        json={"title": "  Trimmed  ", "content": "  Body text  "},
    )

    # Note: this also depends on the DocumentResponse containing content.
    assert response.status_code == 201
    body = response.json()
    assert body["title"] == "Trimmed"
    assert body["content"] == "Body text"


def test_register_document_rejects_content_over_context_window(
    client, db_session, monkeypatch
):
    monkeypatch.setattr(settings, "MODEL_CONTEXT_WINDOW_TOKENS", 6000)

    response = client.post(
        "/api/v1/documents",
        json={"title": "Long contract", "content": "x" * 5000},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": CONTEXT_LIMIT_DETAIL}
    assert db_session.query(Document).count() == 0


def test_document_context_budget_uses_each_apps_settings(session_factory, fake_llm):
    """Document creation and chat must use the request app's context window."""
    from rag_app.api import deps
    from rag_app.main import create_app

    def build_app(context_window_tokens: int):
        app_settings = Settings(  # type: ignore[call-arg]  # _env_file is runtime-only
            _env_file=None,
            OPENAI_API_KEY=SecretStr("sk-test"),
            BASE_URL=SecretStr("https://provider.example/v1"),
            MODEL_CONTEXT_WINDOW_TOKENS=context_window_tokens,
            LOG_LEVEL="CRITICAL",
        )
        app = create_app(app_settings)

        def _override_get_db():
            session = session_factory()
            try:
                yield session
            finally:
                session.close()

        app.dependency_overrides[deps.get_db] = _override_get_db
        app.dependency_overrides[deps.get_llm_client] = lambda: fake_llm
        return app

    small_client = TestClient(build_app(6000), raise_server_exceptions=False)
    large_client = TestClient(build_app(60000), raise_server_exceptions=False)
    try:
        payload = {"title": "Contract", "content": "x" * 5000}

        small_create = small_client.post("/api/v1/documents", json=payload)
        assert small_create.status_code == 422
        assert small_create.json() == {"detail": CONTEXT_LIMIT_DETAIL}

        large_create = large_client.post("/api/v1/documents", json=payload)
        assert large_create.status_code == 201
        document_id = large_create.json()["id"]

        small_chat = small_client.post(
            f"/api/v1/documents/{document_id}/chat",
            json={"question": "What does it say?"},
        )
        assert small_chat.status_code == 422
        assert small_chat.json() == {"detail": CONTEXT_LIMIT_DETAIL}
        assert fake_llm.calls == []

        large_chat = large_client.post(
            f"/api/v1/documents/{document_id}/chat",
            json={"question": "What does it say?"},
        )
        assert large_chat.status_code == 200
        assert len(fake_llm.calls) == 1
    finally:
        small_client.close()
        large_client.close()


def test_get_document_returns_stored_document(client, add_document):
    document = add_document(
        title="Unicode тест",
        content="Line 1\nLine 2 — with punctuation.",
    )

    response = client.get(f"/api/v1/documents/{document.id}")

    assert response.status_code == 200
    assert response.json() == {
        "id": document.id,
        "title": "Unicode тест",
        "content": "Line 1\nLine 2 — with punctuation.",
    }


def test_get_missing_document_returns_404(client):
    response = client.get("/api/v1/documents/999999")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}


@pytest.mark.parametrize(
    "document_id", ["abc", "1.5", "null", "1; DROP TABLE documents"]
)
def test_get_document_with_invalid_id_returns_422(client, document_id):
    response = client.get(f"/api/v1/documents/{document_id}")

    assert response.status_code == 422


@pytest.mark.parametrize("document_id", [0, -1, 2**63, 10**20])
def test_get_document_with_out_of_range_id_returns_422(client, document_id):
    response = client.get(f"/api/v1/documents/{document_id}")

    assert response.status_code == 422


@pytest.mark.parametrize("document_id", [0, -1, 2**63, 10**20])
def test_document_chat_with_out_of_range_id_returns_422(client, document_id, fake_llm):
    response = client.post(
        f"/api/v1/documents/{document_id}/chat",
        json={"question": "What does it say?"},
    )

    assert response.status_code == 422
    assert fake_llm.calls == []


def test_document_chat_returns_grounded_answer_and_usage(
    client, add_document, fake_llm
):
    document = add_document(content="The warranty period is 24 months.")
    fake_llm.reply = "The warranty period is 24 months."

    response = client.post(
        f"/api/v1/documents/{document.id}/chat",
        json={"question": "What is the warranty period?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == document.id
    assert body["question"] == "What is the warranty period?"
    assert body["answer"] == "The warranty period is 24 months."
    assert body["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 5,
        "total_tokens": 8,
    }

    assert len(fake_llm.calls) == 1
    call = fake_llm.calls[0]
    assert call.temperature == 0.0
    assert call.max_tokens == 1000
    assert "The warranty period is 24 months." in call.user_prompt
    assert "What is the warranty period?" in call.user_prompt


def test_document_chat_missing_document_returns_404(client, fake_llm):
    response = client.post(
        "/api/v1/documents/123456/chat",
        json={"question": "What does it say?"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Document with ID 123456 not found."}
    assert fake_llm.calls == []


def test_document_chat_legacy_oversized_document_returns_422_without_llm_call(
    client, add_document, fake_llm, monkeypatch
):
    monkeypatch.setattr(settings, "MODEL_CONTEXT_WINDOW_TOKENS", 6000)
    document = add_document(content="x" * 5000)

    response = client.post(
        f"/api/v1/documents/{document.id}/chat",
        json={"question": "What does it say?"},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": CONTEXT_LIMIT_DETAIL}
    assert fake_llm.calls == []


@pytest.mark.parametrize("content", ["", "   \n\t "])
def test_document_chat_empty_document_returns_guard_message(
    client, add_document, fake_llm, content
):
    document = add_document(content=content)

    response = client.post(
        f"/api/v1/documents/{document.id}/chat",
        json={"question": "What is inside?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == (
        "The document contains no readable text to answer questions from."
    )
    assert body["usage"] == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    assert fake_llm.calls == []


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (LLMTimeoutError("LLM request timed out."), 504),
        (LLMProviderError("LLM provider error: upstream down"), 502),
    ],
)
def test_document_chat_maps_llm_errors(
    client, add_document, fake_llm, error, expected_status
):
    document = add_document(content="Some content.")
    fake_llm.error = error

    response = client.post(
        f"/api/v1/documents/{document.id}/chat",
        json={"question": "What is this about?"},
    )

    assert response.status_code == expected_status
    assert response.json()["detail"] == str(error)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "ab"},
        {"question": "q" * 1001},
        {"question": None},
        {"question": 123},
    ],
)
def test_document_chat_rejects_invalid_questions(
    client, add_document, fake_llm, payload
):
    document = add_document(content="Some content.")

    response = client.post(f"/api/v1/documents/{document.id}/chat", json=payload)

    assert response.status_code == 422
    assert fake_llm.calls == []


@pytest.mark.parametrize("question", ["abc", "q" * 1000])
def test_document_chat_accepts_question_length_boundaries(
    client, add_document, fake_llm, question
):
    document = add_document(content="Some content.")
    fake_llm.reply = "answer"

    response = client.post(
        f"/api/v1/documents/{document.id}/chat",
        json={"question": question},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "answer"
    assert fake_llm.calls[0].user_prompt.endswith(f"Question: {question}")


def test_document_chat_unexpected_error_returns_500_without_leaking_details(
    client, add_document, fake_llm
):
    document = add_document(content="Some content.")
    fake_llm.error = RuntimeError("internal-secret-detail")

    response = client.post(
        f"/api/v1/documents/{document.id}/chat",
        json={"question": "What is this about?"},
    )

    assert response.status_code == 500
    assert "internal-secret-detail" not in response.text
