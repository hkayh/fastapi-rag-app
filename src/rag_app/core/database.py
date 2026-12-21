"""SQLAlchemy engine, session factory, and declarative base for the documents table."""

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from rag_app.core.config import settings


class Base(DeclarativeBase):
    """Declarative base for SQLAlchemy models (currently Document)."""

    pass


_IS_SQLITE = settings.DATABASE_URL.startswith("sqlite")

# check_same_thread=False allows SQLite use across FastAPI request threads.
_connect_args = {"check_same_thread": False} if _IS_SQLITE else {}
engine = create_engine(
    settings.DATABASE_URL,
    connect_args=_connect_args,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(bind=engine)


def get_db():
    """Yield a transactional SQLAlchemy session per request, closing it afterward."""
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
