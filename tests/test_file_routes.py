"""Route tests for POST /api/v1/files/upload and filename sanitization."""

from __future__ import annotations

import pytest

from rag_app.api.v1.routes.file import (
    MAX_FILE_SIZE_BYTES,
    sanitize_filename,
)
from rag_app.models.document import Document


def test_upload_txt_file_extracts_text_and_persists_document(client, db_session):
    response = client.post(
        "/api/v1/files/upload",
        files={"file": ("notes.txt", b"  Hello upload \n", "text/plain")},
    )

    assert response.status_code == 201
    body = response.json()
    assert isinstance(body["id"], int)
    assert body["title"] == "notes.txt"
    assert body["content"] == "Hello upload"

    stored = db_session.query(Document).filter(Document.id == body["id"]).one()
    assert stored.title == "notes.txt"
    assert stored.content == "Hello upload"

    fetched = client.get(f"/api/v1/documents/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json() == body


def test_upload_markdown_file_with_uppercase_extension(client):
    response = client.post(
        "/api/v1/files/upload",
        files={"file": ("GUIDE.MD", b"# Guide\n\nSome instructions.", "text/markdown")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["title"] == "GUIDE.MD"
    assert body["content"] == "# Guide\n\nSome instructions."


def test_upload_pdf_extracts_all_pages(client, pdf_factory):
    pdf_bytes = pdf_factory(["Page one content", "Page two content"])

    response = client.post(
        "/api/v1/files/upload",
        files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["title"] == "report.pdf"
    assert body["content"] == "Page one content\n\nPage two content"


def test_upload_latin1_text_falls_back_and_persists(client):
    response = client.post(
        "/api/v1/files/upload",
        files={"file": ("legacy.txt", b"caf\xe9", "text/plain")},
    )

    assert response.status_code == 201
    assert response.json()["content"] == "café"


def test_upload_empty_file_returns_400_and_persists_nothing(client, db_session):
    response = client.post(
        "/api/v1/files/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "The uploaded file is completely empty."}
    assert db_session.query(Document).count() == 0


def test_upload_oversized_file_returns_413_and_persists_nothing(client, db_session):
    assert MAX_FILE_SIZE_BYTES == 5 * 1024 * 1024
    oversized = b"a" * (MAX_FILE_SIZE_BYTES + 1)

    response = client.post(
        "/api/v1/files/upload",
        files={"file": ("big.txt", oversized, "text/plain")},
    )

    assert response.status_code == 413
    assert response.json() == {
        "detail": "File exceeds maximum allowed size of 5 MB."
    }
    assert db_session.query(Document).count() == 0


@pytest.mark.parametrize("filename", ["malware.exe", "script.sh", "README", "archive.tar.gz"])
def test_upload_unsupported_extension_returns_422(client, db_session, filename):
    response = client.post(
        "/api/v1/files/upload",
        files={"file": (filename, b"some data", "application/octet-stream")},
    )

    assert response.status_code == 422
    assert "Unsupported file format" in response.json()["detail"]
    assert db_session.query(Document).count() == 0


def test_upload_corrupt_pdf_returns_422(client, db_session):
    response = client.post(
        "/api/v1/files/upload",
        files={"file": ("broken.pdf", b"not a real pdf", "application/pdf")},
    )

    assert response.status_code == 422
    assert "Failed to parse PDF document" in response.json()["detail"]
    assert db_session.query(Document).count() == 0


def test_upload_missing_file_field_returns_422(client):
    response = client.post("/api/v1/files/upload")

    assert response.status_code == 422


def test_upload_sanitizes_path_traversal_filename(client):
    response = client.post(
        "/api/v1/files/upload",
        files={"file": ("../../etc/passwd.txt", b"safe content", "text/plain")},
    )

    assert response.status_code == 201
    title = response.json()["title"]
    assert title == "etcpasswd.txt"
    assert "/" not in title
    assert "\\" not in title
    assert ".." not in title


def test_upload_sanitizes_html_tags_in_filename(client):
    response = client.post(
        "/api/v1/files/upload",
        files={
            "file": (
                "<script>alert(x)</script>.txt",
                b"safe content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 201
    title = response.json()["title"]
    assert title == "scriptalert(x)script.txt"
    for dangerous in '<>"\'/\\':
        assert dangerous not in title


def test_upload_long_filename_preserves_supported_extension(client):
    filename = "a" * 250 + ".txt"

    response = client.post(
        "/api/v1/files/upload",
        files={"file": (filename, b"long filename content", "text/plain")},
    )

    assert response.status_code == 201
    body = response.json()
    assert len(body["title"]) <= 200
    assert body["content"] == "long filename content"


@pytest.mark.parametrize(
    ("raw_filename", "expected"),
    [
        ("", "uploaded_document"),
        ("   ", "uploaded_document"),
        ("...", "uploaded_document"),
        ("../../etc/passwd", "etcpasswd"),
        ("a/b\\c.txt", "abc.txt"),
        ("bad\x00name.txt", "badname.txt"),
        ("bad\nname.txt", "badname.txt"),
        (".hidden.txt", "hidden.txt"),
        ('<script>alert("x")</script>.txt', "scriptalert(x)script.txt"),
        ("report:2026?.md", "report2026.md"),
    ],
)
def test_sanitize_filename_removes_dangerous_characters(raw_filename, expected):
    sanitized = sanitize_filename(raw_filename)

    assert sanitized == expected
    assert not any(char in sanitized for char in '/\\<>:|?*"\'')
    assert all(ord(char) >= 32 for char in sanitized)


def test_sanitize_filename_limits_length_to_200_characters():
    sanitized = sanitize_filename("a" * 250 + ".txt")

    assert len(sanitized) == 200
    assert not sanitized.endswith((" ", "."))
