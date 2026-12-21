"""General chat service backed by an LLM client."""

from rag_app.core.llm import LLMClient

DEFAULT_SYSTEM_INSTRUCTION = "You are a helpful, concise AI assistant."


class ChatService:
    """Sends user messages to the LLM and returns the textual response."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def send_message(self, message: str) -> str:
        """Send a message to the LLM and return the textual reply."""
        reply_content, _ = self._llm_client.generate_completion(
            system_prompt=DEFAULT_SYSTEM_INSTRUCTION,
            user_prompt=message,
        )
        return reply_content
