"""SQLAlchemy engine, session factory, and declarative base for the documents table."""

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    """Declarative base for SQLAlchemy models (currently Document)."""
    pass


# check_same_thread=False allows SQLite use across FastAPI request threads.
engine = create_engine(
    "sqlite:///./documents.db",
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(bind=engine)


def get_db():
    """Yield a transactional SQLAlchemy session per request, closing it afterward."""
    with SessionLocal() as session:
        yield session
