"""FastAPI application factory, lifespan management, and logging middleware."""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from rag_app.api.v1.routes.chat import router as chat_router
from rag_app.api.v1.routes.document import router as document_router
from rag_app.api.v1.routes.file import router as upload_router
from rag_app.core.config import (
    DEFAULT_DATABASE_PATH,
    Settings,
    settings,
)
from rag_app.core.database import (
    Base,
    create_db_engine,
    create_session_factory,
    find_legacy_default_database,
)
from rag_app.core.llm import LLMClient
from rag_app.logger import configure_logging, get_logger

configure_logging(settings.LOG_LEVEL)
logger = get_logger(__name__)


def create_app(app_settings: Settings) -> FastAPI:
    """Build and return the FastAPI application."""
    app_settings = app_settings or settings
    configure_logging(app_settings.LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Initialize configuration, LLM client, and tables on startup."""
        configure_logging(app_settings.LOG_LEVEL)
        api_key = app_settings.API_KEY
        api_key_configured = api_key is not None and bool(
            api_key.get_secret_value().strip()
        )
        if app_settings.ENVIRONMENT == "production" and not api_key_configured:
            app.state.engine.dispose()
            raise RuntimeError(
                "API_KEY must be a non-empty value when ENVIRONMENT=production"
            )
        if not api_key_configured:
            logger.warning(
                "Service authentication is disabled in %s mode because no authentication key is configured",
                app_settings.ENVIRONMENT,
            )

        legacy_database = find_legacy_default_database(app_settings.DATABASE_URL)
        if legacy_database is not None:
            logger.warning(
                "Found a legacy database at %s, but the default database is now %s. "
                "Set DATABASE_URL=sqlite:///%s to keep using it or move the file.",
                legacy_database,
                DEFAULT_DATABASE_PATH,
                legacy_database,
            )

        logger.info("Starting %s", app_settings.PROJECT_NAME)
        app.state.llm_client = LLMClient(settings=app_settings)
        try:
            await run_in_threadpool(Base.metadata.create_all, bind=app.state.engine)
            logger.info("Startup complete: database ready and LLM client initialized")
            yield
        finally:
            app.state.llm_client.close()
            app.state.engine.dispose()
            logger.info("Application shutdown complete")

    app = FastAPI(
        title=app_settings.PROJECT_NAME,
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.engine = create_db_engine(app_settings.DATABASE_URL)
    app.state.session_factory = create_session_factory(app.state.engine)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """Log each HTTP request with status code and duration."""
        started_at = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - started_at) * 1000
            logger.exception(
                "Unhandled error during %s %s after %.2f ms",
                request.method,
                request.url.path,
                duration_ms,
            )
            raise

        duration_ms = (time.perf_counter() - started_at) * 1000
        logger.info(
            "%s %s -> %d (%.2f ms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response

    # CORS: no cross-origin access by default. Set CORS_ORIGINS in .env to
    # allow specific origins (e.g. ["https://my-app.example.com"]).
    # Never combine allow_origins=["*"] with allow_credentials=True.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "X-API-Key", "Content-Type"],
    )

    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(document_router, prefix="/api/v1")
    app.include_router(upload_router, prefix="/api/v1")
    return app


app = create_app(settings)


def main():
    """Start the FastAPI application with uvicorn."""
    import uvicorn

    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
