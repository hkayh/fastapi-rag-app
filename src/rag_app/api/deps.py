"""FastAPI dependency-injection providers."""

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from rag_app.core.config import Settings
from rag_app.core.database import get_db
from rag_app.core.llm import LLMClient
from rag_app.services.chat import ChatService
from rag_app.services.document_chat import DocumentChatService

__all__ = [
    "get_db",
    "get_settings",
    "get_llm_client",
    "get_chat_service",
    "get_document_chat_service",
]


def get_settings(request: Request) -> Settings:
    """Return the settings of the application handling the request."""
    return request.app.state.settings


def get_llm_client(request: Request) -> LLMClient:
    """Return the shared LLMClient singleton stored in app.state during lifespan startup."""
    return request.app.state.llm_client


def get_chat_service(llm_client: LLMClient = Depends(get_llm_client)) -> ChatService:
    """Provide a general ChatService bound to the given LLM client."""
    return ChatService(llm_client=llm_client)


def get_document_chat_service(
    db: Session = Depends(get_db),
    llm_client: LLMClient = Depends(get_llm_client),
    app_settings: Settings = Depends(get_settings),
) -> DocumentChatService:
    """Provide a DocumentChatService bound to the current DB session and LLM client."""
    return DocumentChatService(
        db=db,
        llm_client=llm_client,
        context_window_tokens=app_settings.MODEL_CONTEXT_WINDOW_TOKENS,
    )
