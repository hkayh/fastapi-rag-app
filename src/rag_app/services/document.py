"""Write-service operations for documents."""

from sqlalchemy.orm import Session

from rag_app.core.config import DEFAULT_MODEL_CONTEXT_WINDOW_TOKENS
from rag_app.core.context_budget import content_fits_context
from rag_app.core.errors import PromptContextLimitError
from rag_app.models.document import Document
from rag_app.schemas.document import DocumentCreate, DocumentResponse

CONTEXT_LIMIT_DETAIL = (
    "Document content is too large for the configured model context window."
)


def create_document(
    data: DocumentCreate,
    db: Session,
    *,
    context_window_tokens: int = DEFAULT_MODEL_CONTEXT_WINDOW_TOKENS,
) -> DocumentResponse:
    """Persist a new document and return its response schema.

    Args:
        data: Validated document title and content.
        db: Database session.
        context_window_tokens: Model context window the content must fit in.

    Returns:
        The created document with its assigned ID.

    Raises:
        PromptContextLimitError: If the content cannot fit in the model context.
        Propagates any SQLAlchemy error after rolling back the transaction.
    """
    if not content_fits_context(data.content, context_window_tokens):
        raise PromptContextLimitError(CONTEXT_LIMIT_DETAIL)

    document = Document(
        title=data.title,
        content=data.content,
    )

    try:
        db.add(document)
        db.commit()
    except Exception:
        db.rollback()
        raise

    db.refresh(document)

    return DocumentResponse(
        id=document.id,
        title=document.title,
        content=document.content,
    )
