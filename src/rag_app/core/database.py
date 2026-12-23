"""SQLAlchemy engine, session factory, and declarative base for the documents table."""

from pathlib import Path

from fastapi import Request
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from rag_app.core.config import DEFAULT_DATABASE_PATH, DEFAULT_DATABASE_URL


class Base(DeclarativeBase):
    """Declarative base for SQLAlchemy models (currently Document)."""

    pass


def find_legacy_default_database(
    database_url: str, cwd: Path | None = None
) -> Path | None:
    """Return an existing cwd-relative documents.db used by older versions.

    Older versions defaulted to ``sqlite:///./documents.db`` relative to the
    process working directory. Warn only when using the new default database
    and a different legacy file exists in the current working directory.
    """
    if database_url != DEFAULT_DATABASE_URL:
        return None

    legacy_path = (cwd if cwd is not None else Path.cwd()) / "documents.db"
    if legacy_path.resolve() == DEFAULT_DATABASE_PATH.resolve():
        return None
    if legacy_path.is_file():
        return legacy_path
    return None


def create_db_engine(database_url: str) -> Engine:
    """Create a database engine configured for the given database URL."""
    connect_args = (
        {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    )
    return create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        hide_parameters=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker:
    """Create a session factory bound to the given engine."""
    return sessionmaker(bind=engine)


def get_db(request: Request):
    """Yield a transactional SQLAlchemy session per request, closing it afterward."""
    session = request.app.state.session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
