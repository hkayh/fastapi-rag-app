"""
FastAPI Dependency Injection providers.
"""

from typing import Generator
from fastapi import Depends, Request
from sqlalchemy.orm import Session

from agent_lab.core.database import SessionLocal
from agent_lab.core.llm import LLMClient
from agent_lab.services.chat import ChatService
from agent_lab.services.document_chat import DocumentChatService


def get_db() -> Generator[Session, None, None]:
    """Provides a transactional database session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_llm_client(request: Request) -> LLMClient:
    """Extracts the shared singleton LLMClient stored in app.state during lifespan startup."""
    return request.app.state.llm_client


def get_chat_service(llm_client: LLMClient = Depends(get_llm_client)) -> ChatService:
    """Provides general ChatService."""
    return ChatService(llm_client=llm_client)


def get_document_chat_service(
    db: Session = Depends(get_db),
    llm_client: LLMClient = Depends(get_llm_client),
) -> DocumentChatService:
    """Provides DocumentChatService initialized with the current DB session and LLM client."""
    return DocumentChatService(db=db, llm_client=llm_client)
