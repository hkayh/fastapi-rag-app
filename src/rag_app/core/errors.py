"""Domain exceptions for LLM failures."""


class LLMError(Exception):
    """Base domain exception for LLM failures."""


class LLMTimeoutError(LLMError):
    """Raised when the LLM provider fails to respond in time."""


class LLMProviderError(LLMError):
    """Raised when the LLM provider fails due to auth, rate limits, or 5xx."""


class PromptContextLimitError(Exception):
    """Raised when a document prompt cannot fit the configured context window."""
