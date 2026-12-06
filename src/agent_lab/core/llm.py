from openai import OpenAI, APITimeoutError, APIConnectionError, APIStatusError
from agent_lab.core.config import Settings
from agent_lab.core.errors import LLMTimeoutError, LLMProviderError


class LLMClient:
    def __init__(self, settings: Settings):
        self._model = settings.OPENAI_MODEL
        self._client = OpenAI(
            api_key=settings.OPENAI_API_KEY.get_secret_value(),
            base_url=settings.base_url.get_secret_value(),
            timeout=settings.OPENAI_TIMEOUT_SECONDS,
        )

    def generate_completion(self, system_prompt: str, user_prompt: str) -> str:

        try:
            # Using the standard chat completions API
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
            )
            content = response.choices[0].message.content
            if not content:
                raise LLMProviderError("LLM returned an empty response.")
            return content

        except APITimeoutError as exc:
            raise LLMTimeoutError("LLM provider timed out.") from exc
        except (APIConnectionError, APIStatusError) as exc:
            raise LLMProviderError(f"LLM provider error: {str(exc)}") from exc
        except Exception as exc:
            raise LLMProviderError(
                f"Unexpected error communicating with LLM: {str(exc)}"
            ) from exc

    def close(self):
        self._client.close()
