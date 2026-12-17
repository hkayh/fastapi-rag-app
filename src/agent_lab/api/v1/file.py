from fastapi import Form, UploadFile, File, Depends, HTTPException, APIRouter, status
from sqlalchemy.orm import Session
from agent_lab.core.database import get_db
from agent_lab.models.document import Document
from agent_lab.schemas.document import DocumentResponse

from agent_lab.services.text_extractor import TextExtractionError, TextExtractorService
from typing import Annotated


router = APIRouter(prefix="/files", tags=["Files"])

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {"txt", "md", "pdf"}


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
    filename = file.filename or "uploaded_document"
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
