"""Pydantic schemas for document create and response payloads."""

from pydantic import BaseModel, ConfigDict, Field

MAX_DOCUMENT_CONTENT_LENGTH = 5 * 1024 * 1024


class DocumentCreate(BaseModel):
    """Request payload for creating a document."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=MAX_DOCUMENT_CONTENT_LENGTH)


class DocumentResponse(BaseModel):
    """Response payload for a created or fetched document."""

    id: int
    title: str
    content: str
