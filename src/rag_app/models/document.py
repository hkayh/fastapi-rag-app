from sqlalchemy import Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from rag_app.core.database import Base


class Document(Base):
    """SQLAlchemy model for the documents table."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
