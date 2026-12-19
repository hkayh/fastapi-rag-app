"""File upload endpoint: extract text from .txt/.md/.pdf and persist as a document."""

import re

from fastapi import UploadFile, File, Depends, HTTPException, APIRouter, status
from rag_app.api.auth import get_api_key
from sqlalchemy.orm import Session
from rag_app.core.database import get_db
from rag_app.models.document import Document
from rag_app.schemas.document import DocumentResponse

from rag_app.services.text_extractor import TextExtractionError, TextExtractorService


router = APIRouter(
    prefix="/files",
    tags=["Files"],
    dependencies=[Depends(get_api_key)],
)

# 5 MB cap protects memory and disk from oversized uploads.
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {"txt", "md", "pdf"}


def sanitize_filename(filename: str) -> str:
    """Sanitize a user-provided filename for safe use as a document title.

    Removes path separators, HTML-dangerous characters, null bytes, and
    control characters. Limits length to 200 characters (matching the
    Document.title column). Falls back to 'uploaded_document' when the
    result is empty.
    """
    if not filename:
        return "uploaded_document"

    # Remove path separators to prevent path traversal.
    sanitized = filename.replace("/", "").replace("\\", "")

    # Remove dangerous characters (HTML injection, shell metacharacters,
    # null bytes, and other control characters).
    sanitized = re.sub(r'[<>:|?*\x00-\x1f]', "", sanitized)
    sanitized = sanitized.replace('"', "").replace("'", "")

    # Strip leading dots (hidden files) and surrounding whitespace.
    sanitized = sanitized.lstrip(". ").strip()

    # Limit length to match Document.title column (String(200)).
    if len(sanitized) > 200:
        sanitized = sanitized[:200].rstrip(" .")

    return sanitized or "uploaded_document"


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a file (.txt, .md, .pdf) and save extracted content",
)
async def upload_document(
    file: UploadFile = File(..., description="The document file to upload"),
    db: Session = Depends(get_db),
):
    """Upload a file, extract its text, and persist it as a document.

    Args:
        file: The uploaded document file.
        db: Database session dependency.

    Returns:
        The created document with extracted content.

    Raises:
        HTTPException 413: If the file exceeds the 5 MB size limit.
        HTTPException 400: If the file is empty.
        HTTPException 422: If the file type is unsupported or text extraction fails.
    """
    filename = sanitize_filename(file.filename or "uploaded_document")
    extension = filename.split(".")[-1].lower() if "." in filename else ""

    file_bytes = await file.read()
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
        )
    if len(file_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is completely empty.",
        )
    try:
        extracted_content = TextExtractorService.extract_text(
            filename=filename, file_bytes=file_bytes
        )
    except TextExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )

    new_doc = Document(
        title=filename,
        content=extracted_content,
    )
    db.add(new_doc)
    db.commit()
    db.refresh(new_doc)

    return new_doc
