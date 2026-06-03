from fastapi import APIRouter, Depends, Request

from app.config import get_settings
from app.limiter import limiter
from app.schemas import Citation, QueryRequest, QueryResponse
from app.services.query import QueryService, get_query_service

router = APIRouter(tags=["query"])
settings = get_settings()


@router.post("/query", response_model=QueryResponse)
@limiter.limit(settings.rate_limit_query)
async def query(
    request: Request,
    payload: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    result = await service.answer_question(payload.question)

    citations = [
        Citation(
            source=str(doc.metadata.get("source", "unknown")),
            chunk_index=int(doc.metadata.get("chunk_index", -1)),
            score=doc.score,
            text=doc.text,
        )
        for doc in result.documents
    ]

    return QueryResponse(
        answer=result.answer,
        citations=citations,
        search_query=result.search_query,
        attempts=result.attempts,
        found_relevant=result.found_relevant,
    )
