from fastapi import APIRouter, Depends, HTTPException, status
from agent_lab.api.deps import get_chat_service
from agent_lab.core.errors import LLMProviderError, LLMTimeoutError
from agent_lab.schemas.chat import ChatRequest, ChatResponse
from agent_lab.services.chat import ChatService

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse, status_code=status.HTTP_200_OK)
def send_chat_message(
    payload: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    try:
        reply_text = chat_service.send_message(payload.message)
        return ChatResponse(reply=reply_text)
    except LLMTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)
        )
    except LLMProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
