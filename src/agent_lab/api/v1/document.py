"""
Document API Endpoints.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from agent_lab.api.deps import get_db, get_document_chat_service
from agent_lab.models.document import Document
from agent_lab.core.errors import LLMProviderError, LLMTimeoutError
from agent_lab.schemas.chat import DocumentChatRequest, DocumentChatResponse
from agent_lab.schemas.document import DocumentCreate, DocumentResponse
from agent_lab.services.document import create_document
from agent_lab.services.document_chat import DocumentChatService, DocumentNotFoundError

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def register_document(payload: DocumentCreate, db: Session = Depends(get_db)):
    """Registers a new document."""
    return create_document(db, title=payload.title, content=payload.content)


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(document_id: int, db: Session = Depends(get_db)):
    """Retrieves document details by ID."""
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return doc


@router.post(
    "/{document_id}/chat",
    response_model=DocumentChatResponse,
    status_code=status.HTTP_200_OK,
)
def chat_with_document(
    document_id: int,
    request: DocumentChatRequest,
    service: DocumentChatService = Depends(get_document_chat_service),
):
    """Performs strict, grounded question answering on the given document."""
    try:
        return service.answer_question(document_id, request)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except LLMTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)
        )
    except LLMProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
