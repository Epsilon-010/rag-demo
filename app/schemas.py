from typing import Any

from pydantic import BaseModel, Field


class IngestEnqueuedResponse(BaseModel):
    job_id: str
    status: str = "queued"
    filename: str
    message: str = "Document queued for processing."


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    detail: dict[str, Any] | str | None = None


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)


class Citation(BaseModel):
    source: str
    chunk_index: int
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    search_query: str
    attempts: int
    found_relevant: bool
