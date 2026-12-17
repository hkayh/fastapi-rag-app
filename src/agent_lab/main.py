from contextlib import asynccontextmanager
from fastapi import FastAPI
from agent_lab.core.config import settings
from agent_lab.core.llm import LLMClient
from agent_lab.api.v1.chat import router as chat_router
from agent_lab.api.v1.document import router as document_router
from agent_lab.api.v1.file import router as upload_router

from agent_lab.core.database import engine, Base


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.llm_client = LLMClient(settings=settings)
    Base.metadata.create_all(bind=engine)
    yield
    app.state.llm_client.close()


app = FastAPI(
    title=settings.PROJECT_NAME,
    lifespan=lifespan,
)

app.include_router(chat_router, prefix="/api/v1")
app.include_router(document_router, prefix="/api/v1")
app.include_router(upload_router, prefix="/api/v1")
