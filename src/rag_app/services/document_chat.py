"""
Document Chat Service.
Implements factual, document-grounded question answering (RAG-lite).
"""

from sqlalchemy.orm import Session

from rag_app.core.config import DEFAULT_MODEL_CONTEXT_WINDOW_TOKENS
from rag_app.core.context_budget import (
    DOCUMENT_CHAT_MAX_OUTPUT_TOKENS,
    build_document_prompts,
    prompt_fits_context,
)
from rag_app.core.errors import PromptContextLimitError
from rag_app.models.document import Document
from rag_app.core.llm import LLMClient
from rag_app.schemas.chat import ChatUsage, DocumentChatRequest, DocumentChatResponse
from rag_app.services.document import CONTEXT_LIMIT_DETAIL


class DocumentNotFoundError(Exception):
    """Domain exception raised when a requested document does not exist."""

    pass


class DocumentChatService:
    def __init__(
        self,
        db: Session,
        llm_client: LLMClient,
        *,
        context_window_tokens: int = DEFAULT_MODEL_CONTEXT_WINDOW_TOKENS,
    ) -> None:
        self.db = db
        self.llm_client = llm_client
        self.context_window_tokens = context_window_tokens

    def _get_document(self, document_id: int) -> Document:
        """Fetch a document by ID, raising if it does not exist."""
        document = self.db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise DocumentNotFoundError(f"Document with ID {document_id} not found.")
        return document

    def _build_prompts(self, context_text: str, question: str) -> tuple[str, str]:
        """Build system/user prompts that constrain the LLM to the document context.

        XML tags wrap the document text to guard against prompt injection from
        untrusted document content.
        """
        # XML escaping protects the structural <context> boundary; semantic prompt
        # injection remains possible, so this is defense-in-depth rather than a sole boundary.
        return build_document_prompts(context_text, question)

    def answer_question(
        self, document_id: int, request: DocumentChatRequest
    ) -> DocumentChatResponse:
        document = self._get_document(document_id)
        document_id = document.id
        content = document.content
        # Release the checked-out DB connection before waiting on the provider.
        self.db.close()

        # Empty document guard: Avoid unnecessary LLM calls if there is no text
        if not content or not content.strip():
            return DocumentChatResponse(
                document_id=document_id,
                answer="The document contains no readable text to answer questions from.",
                usage=ChatUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            )

        system_prompt, user_prompt = self._build_prompts(
            context_text=content,
            question=request.question,
        )
        if not prompt_fits_context(
            system_prompt,
            user_prompt,
            self.context_window_tokens,
        ):
            raise PromptContextLimitError(CONTEXT_LIMIT_DETAIL)

        # temperature=0.0 enforces strict factual extraction without creative drift
        answer, usage_data = self.llm_client.generate_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=DOCUMENT_CHAT_MAX_OUTPUT_TOKENS,
        )

        return DocumentChatResponse(
            document_id=document_id,
            question=request.question,
            answer=answer,
            usage=ChatUsage(**usage_data),
        )
