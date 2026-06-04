import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.clients.embeddings import get_embedding_model
from app.clients.reranker import get_reranker
from app.config import get_settings
from app.limiter import limiter
from app.routers import ingest, query

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the models once at startup so the first request is not slow.
    await asyncio.to_thread(get_embedding_model)
    await asyncio.to_thread(get_reranker)
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.include_router(ingest.router)
app.include_router(query.router)


@app.get("/health", tags=["infra"])
def health() -> dict[str, str]:
    return {"status": "ok", "environment": settings.environment}
