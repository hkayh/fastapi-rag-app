from sqlalchemy.orm import Session
from fastapi import Depends

from agent_lab.models.document import Document
from agent_lab.schemas.document import DocumentCreate, DocumentResponse


def create_document(
    data: DocumentCreate,
    db: Session,
) -> DocumentResponse:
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
    )
