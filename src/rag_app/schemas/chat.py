"""Pydantic schemas for chat request/response payloads."""

from pydantic import BaseModel, Field

MAX_DOCUMENT_QUESTION_LENGTH = 1000


class ChatRequest(BaseModel):
    """Request payload for a free-form chat message."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="The user's question or message",
    )


class ChatResponse(BaseModel):
    """Response payload containing the assistant's reply."""

    reply: str


class DocumentChatRequest(BaseModel):
    """Payload sent by the client to query a document."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=MAX_DOCUMENT_QUESTION_LENGTH,
        description="The question to ask about the document content.",
        examples=["What are the payment milestones defined in the contract?"],
    )


class ChatUsage(BaseModel):
    """Token consumption metrics from the LLM provider."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class DocumentChatResponse(BaseModel):
    """Structured response returned to the client."""

    document_id: int
    question: str | None = None
    answer: str
    usage: ChatUsage
