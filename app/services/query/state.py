from pydantic import BaseModel, Field

from app.clients.vector_store import SearchResult


class RelevanceGrade(BaseModel):
    is_relevant: bool = Field(description="True if the context can answer the question.")
    reason: str = Field(default="")


class QueryState(BaseModel):
    question: str
    search_query: str = ""
    documents: list[SearchResult] = Field(default_factory=list)
    is_relevant: bool = False
    attempts: int = 0
    answer: str = ""


class QueryResult(BaseModel):
    answer: str
    documents: list[SearchResult]
    search_query: str
    attempts: int
    found_relevant: bool
