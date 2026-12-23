"""Shared pytest fixtures for the RAG API test suite.

The fixtures and test environment defaults intentionally isolate every test from:

* the developer's real ``.env`` settings and shell environment,
* the on-disk ``documents.db`` database,
* any real network call to the LLM provider.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Install deterministic configuration before importing application modules.
# ``rag_app.core.config`` instantiates global Settings at import time, so
# required provider fields must be present even on a clean checkout without
# a developer .env file. Environment variables take precedence over .env.
_TEST_ENV = {
    "PROJECT_NAME": "Document Assistant",
    "ENVIRONMENT": "test",
    "CORS_ORIGINS": "[]",
    "OPENAI_API_KEY": "sk-test",
    "BASE_URL": "https://provider.invalid/v1",
    "OPENAI_MODEL": "test-model",
    "OPENAI_TIMEOUT_SECONDS": "30",
    "MODEL_CONTEXT_WINDOW_TOKENS": "128000",
    "LOG_LEVEL": "INFO",
    "DATABASE_URL": "sqlite:///:memory:",
    "HOST": "127.0.0.1",
    "PORT": "8000",
}
os.environ.update(_TEST_ENV)
# Keep API_KEY unset so Settings constructed by tests without auth default to
# disabled auth; the fixture below also disables it on the global settings.
os.environ.pop("API_KEY", None)
os.environ.pop("base_url", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402

from rag_app.core.config import settings  # noqa: E402
from rag_app.core.database import Base  # noqa: E402
from rag_app.models.document import Document  # noqa: E402, F401

DEFAULT_USAGE: dict[str, int] = {
    "prompt_tokens": 3,
    "completion_tokens": 5,
    "total_tokens": 8,
}


@dataclass
class LLMCall:
    """Recorded arguments for a single FakeLLMClient completion call."""

    system_prompt: str
    user_prompt: str
    temperature: float
    max_tokens: int


class FakeLLMClient:
    """Deterministic, offline stand-in for ``rag_app.core.llm.LLMClient``."""

    def __init__(
        self,
        reply: str = "stub reply",
        usage: dict[str, int] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.reply = reply
        self.usage = dict(usage) if usage is not None else dict(DEFAULT_USAGE)
        self.error = error
        self.calls: list[LLMCall] = []
        self.closed = False

    def generate_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> tuple[str, dict[str, int]]:
        self.calls.append(
            LLMCall(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        if self.error is not None:
            raise self.error
        return self.reply, dict(self.usage)

    def close(self) -> None:
        self.closed = True


_SETTING_NAMES = (
    "PROJECT_NAME",
    "ENVIRONMENT",
    "API_KEY",
    "CORS_ORIGINS",
    "OPENAI_API_KEY",
    "BASE_URL",
    "OPENAI_MODEL",
    "OPENAI_TIMEOUT_SECONDS",
    "MODEL_CONTEXT_WINDOW_TOKENS",
    "LOG_LEVEL",
    "DATABASE_URL",
    "HOST",
    "PORT",
)


@pytest.fixture(autouse=True)
def _isolate_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore global settings after every test and disable auth by default."""
    for name in _SETTING_NAMES:
        monkeypatch.setattr(settings, name, getattr(settings, name))
    monkeypatch.setattr(settings, "API_KEY", None)
    yield


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    """Return a fake LLM client that records calls and never hits the network."""
    return FakeLLMClient()


@pytest.fixture
def db_engine(tmp_path):
    """Create an isolated SQLite database with the application schema."""
    db_path = tmp_path / "test.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def session_factory(db_engine) -> sessionmaker:
    """Return a session factory bound to the isolated test database."""
    return sessionmaker(bind=db_engine)


@pytest.fixture
def db_session(session_factory) -> Session:
    """Yield a SQLAlchemy session for direct service/database assertions."""
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def add_document(db_session: Session):
    """Insert a document directly into the test database and return it."""

    def _add_document(title: str = "Test Document", content: str = "Test content"):
        document = Document(title=title, content=content)
        db_session.add(document)
        db_session.commit()
        db_session.refresh(document)
        return document

    return _add_document


@pytest.fixture
def test_app(session_factory, fake_llm):
    """The FastAPI app with DB and LLM dependencies overridden for tests.

    The ASGI lifespan is intentionally not entered by the ``client`` fixture
    so no real ``documents.db`` file or real OpenAI client is created.
    """
    import rag_app.core.database as core_database
    import rag_app.main as main_module
    from rag_app.api import deps

    app = main_module.app
    previous_overrides = dict(app.dependency_overrides)

    def _override_get_db():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    # All routes share the single core.database.get_db dependency.
    assert deps.get_db is core_database.get_db
    app.dependency_overrides[core_database.get_db] = _override_get_db
    app.dependency_overrides[deps.get_llm_client] = lambda: fake_llm

    try:
        yield app
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)


@pytest.fixture
def client(test_app) -> TestClient:
    """HTTP test client that surfaces server errors as real 500 responses."""
    test_client = TestClient(test_app, raise_server_exceptions=False)
    try:
        yield test_client
    finally:
        test_client.close()


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf_bytes(pages: list[str]) -> bytes:
    """Build a minimal valid PDF containing the given text on each page."""
    objects: list[str] = []
    first_page_object = 4
    kids = " ".join(
        f"{first_page_object + index * 2} 0 R" for index in range(len(pages))
    )
    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for index, page_text in enumerate(pages):
        content_object = first_page_object + index * 2 + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_object} 0 R "
            f"/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({_escape_pdf_text(page_text)}) Tj ET"
        stream_bytes = stream.encode("latin-1")
        objects.append(
            f"<< /Length {len(stream_bytes)} >>\nstream\n{stream}\nendstream"
        )

    output = b"%PDF-1.4\n"
    offsets: list[int] = []
    for obj_number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{obj_number} 0 obj\n{body}\nendobj\n".encode("latin-1")

    xref_offset = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode("ascii")
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")
    return output


@pytest.fixture
def pdf_factory():
    """Return a helper that builds minimal PDF documents with real text."""
    return build_pdf_bytes
