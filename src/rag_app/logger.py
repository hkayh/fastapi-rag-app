"""Centralized logging configuration for the RAG application.

Usage:
    from rag_app.logger import configure_logging, get_logger

    configure_logging("INFO")
    logger = get_logger(__name__)
    logger.info("Application started")
"""

from __future__ import annotations

import logging
import os
import sys
from typing import TextIO

APP_LOGGER_NAME = "rag_app"
DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_HANDLER_MARKER = "_rag_app_handler"


def resolve_log_level(level: str | int | None = None) -> int:
    """Resolve a log level from an argument or the LOG_LEVEL environment variable.

    Unknown level names fall back to INFO so a typo cannot prevent logging.
    """
    if level is None:
        level = os.getenv("LOG_LEVEL", "INFO")

    if isinstance(level, int):
        return level

    normalized = str(level).strip().upper()
    resolved = logging.getLevelName(normalized)
    return resolved if isinstance(resolved, int) else logging.INFO


def configure_logging(
    level: str | int | None = None,
    *,
    stream: TextIO | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure and return the application logger.

    The configuration is idempotent: repeated calls update the existing
    application handler instead of adding duplicate handlers. Pass
    ``force=True`` to replace the handler owned by this module.

    Args:
        level: Log level name/number, or None to use ``LOG_LEVEL`` (default INFO).
        stream: Destination stream; defaults to ``sys.stdout``.
        force: Remove and recreate this module's handler.
    """
    logger = logging.getLogger(APP_LOGGER_NAME)
    log_level = resolve_log_level(level)
    logger.setLevel(log_level)
    logger.propagate = False

    app_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, _HANDLER_MARKER, False)
    ]

    if force:
        for handler in app_handlers:
            logger.removeHandler(handler)
            handler.close()
        app_handlers = []

    if not app_handlers:
        handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
        handler.setFormatter(
            logging.Formatter(DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)
        )
        handler.setLevel(log_level)
        setattr(handler, _HANDLER_MARKER, True)
        logger.addHandler(handler)
    else:
        for handler in app_handlers:
            handler.setLevel(log_level)
            if stream is not None and hasattr(handler, "setStream"):
                handler.setStream(stream)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger inside the ``rag_app`` logger hierarchy.

    Names such as ``__name__`` are accepted as-is; shorter names are placed
    under the ``rag_app`` namespace so they share the same configuration.
    """
    if not name:
        return logging.getLogger(APP_LOGGER_NAME)
    if name == APP_LOGGER_NAME or name.startswith(f"{APP_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{APP_LOGGER_NAME}.{name}")
