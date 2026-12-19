"""FastAPI application factory and lifespan management for the Document Assistant RAG API."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from rag_app.core.config import settings
from rag_app.core.llm import LLMClient
from rag_app.api.v1.routes.chat import router as chat_router
from rag_app.api.v1.routes.document import router as document_router
from rag_app.api.v1.routes.file import router as upload_router

from rag_app.core.database import engine, Base


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the LLM client and create database tables on startup; close the client on shutdown."""

    app.state.llm_client = LLMClient(settings=settings)
    Base.metadata.create_all(bind=engine)
    yield
    app.state.llm_client.close()


app = FastAPI(
    title=settings.PROJECT_NAME,
    lifespan=lifespan,
)

# CORS: no cross-origin access by default. Set CORS_ORIGINS in .env to
# allow specific origins (e.g. ["https://my-app.example.com"]).
# Never combine allow_origins=["*"] with allow_credentials=True.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "X-API-Key", "Content-Type"],
)

app.include_router(chat_router, prefix="/api/v1")
app.include_router(document_router, prefix="/api/v1")
app.include_router(upload_router, prefix="/api/v1")


def main():
    """Start the FastAPI application with uvicorn."""
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
