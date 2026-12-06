from agent_lab.core.llm import LLMClient

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are a helpful and concise Document Assistant. "
    "Provide clear, accurate, and objective answers."
)


class ChatService:
    def __init__(self, llm_client: LLMClient):
        self._llm_client = llm_client

    def answer_general_chat(self, user_message: str) -> str:
        return self._llm_client.generate_completion(
            system_prompt=DEFAULT_SYSTEM_INSTRUCTION,
            user_prompt=user_message,
        )
