from contextlib import asynccontextmanager
from fastapi import FastAPI
from agent_lab.core.config import settings
from agent_lab.core.llm import LLMClient
from agent_lab.api.v1.chat import router as chat_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.llm_client = LLMClient(settings=settings)
    yield
    app.state.llm_client.close()


app = FastAPI(
    title=settings.PROJECT_NAME,
    lifespan=lifespan,
)

app.include_router(chat_router, prefix="/api/v1")
