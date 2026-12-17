from agent_lab.core.llm import LLMClient

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are a helpful and concise Document Assistant. "
    "Provide clear, accurate, and objective answers."
)


from agent_lab.core.llm import LLMClient


class ChatService:
    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def send_message(self, message: str) -> str:
        """Sends a message to the LLM and returns the textual response."""
        system_prompt = "You are a helpful, concise AI assistant."
        # Unpack the tuple: (content, usage)
        reply_content, _ = self._llm_client.generate_completion(
            system_prompt=system_prompt,
            user_prompt=message,
        )
        return reply_content
