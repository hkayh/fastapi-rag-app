"""General chat endpoint backed by the LLM."""

from fastapi import APIRouter, Depends, HTTPException, status

from rag_app.api.auth import get_api_key
from rag_app.api.deps import get_chat_service
from rag_app.core.errors import LLMProviderError, LLMTimeoutError
from rag_app.schemas.chat import ChatRequest, ChatResponse
from rag_app.services.chat import ChatService

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
    dependencies=[Depends(get_api_key)],
)


@router.post("", response_model=ChatResponse, status_code=status.HTTP_200_OK)
def send_chat_message(
    payload: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Send a free-form message and receive a textual reply.

    Args:
        payload: The user's message.
        chat_service: ChatService dependency.

    Returns:
        The assistant's reply.

    Raises:
        HTTPException 504: If the LLM call times out.
        HTTPException 502: If the LLM provider errors.
    """
    try:
        reply_text = chat_service.send_message(payload.message)
        return ChatResponse(reply=reply_text)
    except LLMTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)
        )
    except LLMProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
