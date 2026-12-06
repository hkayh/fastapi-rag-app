from fastapi import Request
from agent_lab.core.llm import LLMClient
from agent_lab.services.chat import ChatService


def get_llm_client(request: Request) -> LLMClient:
    """Fetch the shared LLMClient stored in app.state during lifespan."""
    return request.app.state.llm_client


def get_chat_service(request: Request) -> ChatService:
    """Compose the ChatService by injecting the LLMClient."""
    client = get_llm_client(request)
    return ChatService(llm_client=client)
