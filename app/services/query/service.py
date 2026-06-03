from functools import lru_cache

from app.clients.embeddings import get_embedding_model
from app.clients.llm import get_llm
from app.clients.reranker import get_reranker
from app.clients.vector_store import get_vector_store
from app.config import get_settings
from app.services.query.graph import build_query_graph
from app.services.query.nodes import QueryNodes
from app.services.query.state import QueryResult, QueryState


class QueryService:
    def __init__(self, graph) -> None:
        self._graph = graph

    async def answer_question(self, question: str) -> QueryResult:
        initial = QueryState(question=question, search_query=question)
        final = await self._graph.ainvoke(initial)
        state = final if isinstance(final, QueryState) else QueryState(**final)
        return QueryResult(
            answer=state.answer,
            documents=state.documents if state.is_relevant else [],
            search_query=state.search_query,
            attempts=state.attempts,
            found_relevant=state.is_relevant,
        )


@lru_cache
def get_query_service() -> QueryService:
    settings = get_settings()
    nodes = QueryNodes(
        llm=get_llm(),
        embedder=get_embedding_model(),
        store=get_vector_store(),
        reranker=get_reranker(),
        top_k=settings.retrieval_top_k,
        top_n=settings.rerank_top_n,
    )
    graph = build_query_graph(nodes, settings.max_query_rewrites)
    return QueryService(graph)
