"""File upload endpoint: extract text from .txt/.md/.pdf and persist as a document."""

import re

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from rag_app.api.auth import get_api_key
from rag_app.api.deps import get_db, get_settings
from rag_app.core.config import Settings
from rag_app.core.context_budget import (
    content_fits_context,
    max_document_content_chars,
)
from rag_app.logger import get_logger
from rag_app.models.document import Document
from rag_app.schemas.document import (
    MAX_DOCUMENT_CONTENT_LENGTH,
    DocumentResponse,
)
from rag_app.services.document import CONTEXT_LIMIT_DETAIL
from rag_app.services.text_extractor import TextExtractionError, TextExtractorService

router = APIRouter(
    prefix="/files",
    tags=["Files"],
    dependencies=[Depends(get_api_key)],
)

# Request-level guard rejects oversized bodies before multipart form parsing.
# The file cap itself is enforced exactly by _read_limited; the extra budget
# covers multipart boundaries and part headers for a legitimate max-size file.
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_REQUEST_BYTES = MAX_FILE_SIZE_BYTES + 64 * 1024
UPLOAD_CHUNK_SIZE = 64 * 1024
ALLOWED_EXTENSIONS = {"txt", "md", "pdf"}
SUPPORTED_FORMATS_MESSAGE = "Supported: .txt, .md, .pdf"
MAX_FILENAME_LENGTH = 200

logger = get_logger(__name__)


def _extension_of(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def sanitize_filename(filename: str) -> str:
    """Sanitize a user-provided filename for safe use as a document title.

    Removes path separators, HTML-dangerous characters, null bytes, and
    control characters. Limits length to 200 characters while preserving the
    file extension when possible. Falls back to 'uploaded_document' when the
    result is empty.
    """
    if not filename:
        return "uploaded_document"

    # Remove path separators to prevent path traversal.
    sanitized = filename.replace("/", "").replace("\\", "")

    # Remove dangerous characters (HTML injection, shell metacharacters,
    # null bytes, and other control characters).
    sanitized = re.sub(r"[<>:|?*\x00-\x1f]", "", sanitized)
    sanitized = sanitized.replace('"', "").replace("'", "")

    # Strip leading dots (hidden files) and surrounding whitespace.
    sanitized = sanitized.lstrip(". ").strip()

    # Limit length to match Document.title column (String(200)).
    if len(sanitized) > MAX_FILENAME_LENGTH:
        stem, dot, extension = sanitized.rpartition(".")
        if dot and extension and len(extension) + 1 < MAX_FILENAME_LENGTH:
            max_stem_length = MAX_FILENAME_LENGTH - len(extension) - 1
            stem = stem[:max_stem_length].rstrip(" .")
            sanitized = f"{stem}.{extension}"
        else:
            sanitized = sanitized[:MAX_FILENAME_LENGTH].rstrip(" .")

    return sanitized or "uploaded_document"


def _read_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in chunks and abort as soon as it exceeds max_bytes."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = file.file.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    "File exceeds maximum allowed size of "
                    f"{max_bytes // (1024 * 1024)} MB."
                ),
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a file (.txt, .md, .pdf) and save extracted content",
    max_body_size=MAX_UPLOAD_REQUEST_BYTES,
)
def upload_document(
    file: UploadFile = File(..., description="The document file to upload"),
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_settings),
):
    """Upload a file, extract its text, and persist it as a document.

    Args:
        file: The uploaded document file.
        db: Database session dependency.
        app_settings: Application settings for the request.

    Returns:
        The created document with extracted content.

    Raises:
        HTTPException 413: If the file exceeds the 5 MB size limit.
        HTTPException 400: If the file is empty.
        HTTPException 422: If extraction fails or content exceeds size limits.
    """
    filename = sanitize_filename(file.filename or "uploaded_document")
    extension = _extension_of(filename)
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Unsupported file format: '.{extension}'. "
                f"{SUPPORTED_FORMATS_MESSAGE}"
            ),
        )

    file_bytes = _read_limited(file, MAX_FILE_SIZE_BYTES)
    if len(file_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is completely empty.",
        )

    context_window_tokens = app_settings.MODEL_CONTEXT_WINDOW_TOKENS
    max_extract_chars = min(
        MAX_DOCUMENT_CONTENT_LENGTH,
        max_document_content_chars(context_window_tokens),
    )
    try:
        extracted_content = TextExtractorService.extract_text(
            filename=filename,
            file_bytes=file_bytes,
            max_chars=max_extract_chars,
        )
    except TextExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    if len(extracted_content) > MAX_DOCUMENT_CONTENT_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Extracted document content exceeds the maximum allowed length.",
        )
    if not content_fits_context(extracted_content, context_window_tokens):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=CONTEXT_LIMIT_DETAIL,
        )

    new_doc = Document(
        title=filename,
        content=extracted_content,
    )
    try:
        db.add(new_doc)
        db.commit()
    except Exception:
        db.rollback()
        raise
    db.refresh(new_doc)

    logger.info(
        "Stored uploaded document id=%s title=%r size_bytes=%d",
        new_doc.id,
        new_doc.title,
        len(file_bytes),
    )
    return DocumentResponse(id=new_doc.id, title=new_doc.title, content=new_doc.content)
