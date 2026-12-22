"""Core LLM client wrapper.

Manages the OpenAI SDK instance and maps provider exceptions to domain errors.
"""

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from rag_app.core.config import Settings
from rag_app.core.errors import LLMProviderError, LLMTimeoutError
from rag_app.logger import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Wrapper around the OpenAI SDK providing lifecycle control and error-boundary mapping."""

    def __init__(self, settings: Settings) -> None:
        self.model = settings.OPENAI_MODEL
        self._client = OpenAI(
            api_key=settings.OPENAI_API_KEY.get_secret_value(),
            base_url=settings.BASE_URL.get_secret_value(),
            timeout=settings.OPENAI_TIMEOUT_SECONDS,
        )

    def generate_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> tuple[str, dict[str, int]]:
        """Execute a completion call against the provider.

        Returns:
            tuple[str, dict]: (completion_text, usage_metrics)

        Raises:
            LLMTimeoutError: When provider call exceeds configured timeout.
            LLMProviderError: On connection failure, bad auth, or provider downtime.
        """
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content or ""

            usage = {
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens
                if response.usage
                else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
            }
            return content, usage

        except APITimeoutError as exc:
            logger.warning("LLM request timed out (%s)", type(exc).__name__)
            raise LLMTimeoutError("LLM request timed out.") from exc
        except (APIConnectionError, APIStatusError) as exc:
            status_code = exc.status_code if isinstance(exc, APIStatusError) else None
            logger.error(
                "LLM provider error (%s, status=%s)",
                type(exc).__name__,
                status_code,
            )
            raise LLMProviderError("LLM provider error") from exc
        except Exception as exc:
            logger.error(
                "Unexpected error communicating with LLM (%s)",
                type(exc).__name__,
            )
            raise LLMProviderError("LLM provider error") from exc

    def close(self) -> None:
        """Close the OpenAI HTTP client during FastAPI shutdown."""
        self._client.close()
