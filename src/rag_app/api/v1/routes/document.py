"""Document API endpoints: create, fetch, and chat with documents."""

from fastapi import APIRouter, Depends, HTTPException, status
from rag_app.api.auth import get_api_key
from sqlalchemy.orm import Session

from rag_app.api.deps import get_db, get_document_chat_service
from rag_app.models.document import Document
from rag_app.core.errors import LLMProviderError, LLMTimeoutError
from rag_app.schemas.chat import DocumentChatRequest, DocumentChatResponse
from rag_app.schemas.document import DocumentCreate, DocumentResponse
from rag_app.services.document import create_document
from rag_app.services.document_chat import DocumentChatService, DocumentNotFoundError

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
    dependencies=[Depends(get_api_key)],
)


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def register_document(payload: DocumentCreate, db: Session = Depends(get_db)):
    """Register a new document.

    Args:
        payload: Document title and content.
        db: Database session dependency.

    Returns:
        The created document with its assigned ID.
    """
    return create_document(payload, db)


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(document_id: int, db: Session = Depends(get_db)):
    """Retrieve a document by ID.

    Args:
        document_id: ID of the document to fetch.
        db: Database session dependency.

    Returns:
        The matching document.

    Raises:
        HTTPException 404: If no document exists with the given ID.
    """
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return DocumentResponse(id=doc.id, title=doc.title, content=doc.content)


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
    """Answer a question strictly from the given document's content (RAG-lite).

    Args:
        document_id: ID of the document to question.
        request: The user's question.
        service: DocumentChatService dependency.

    Returns:
        Grounded answer with token usage.

    Raises:
        HTTPException 404: If the document does not exist.
        HTTPException 504: If the LLM call times out.
        HTTPException 502: If the LLM provider errors.
    """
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
