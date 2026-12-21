"""Write-service operations for documents."""

from sqlalchemy.orm import Session

from rag_app.models.document import Document
from rag_app.schemas.document import DocumentCreate, DocumentResponse


def create_document(
    data: DocumentCreate,
    db: Session,
) -> DocumentResponse:
    """Persist a new document and return its response schema.

    Args:
        data: Validated document title and content.
        db: Database session.

    Returns:
        The created document with its assigned ID.

    Raises:
        Propagates any SQLAlchemy error after rolling back the transaction.
    """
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
