import asyncio

from app.clients.embeddings import EmbeddingModel
from app.clients.llm import LLMClient
from app.clients.reranker import Reranker
from app.clients.vector_store import SearchResult, VectorStore
from app.services.query import prompts
from app.services.query.state import QueryState, RelevanceGrade


class QueryNodes:
    def __init__(
        self,
        llm: LLMClient,
        embedder: EmbeddingModel,
        store: VectorStore,
        reranker: Reranker,
        top_k: int,
        top_n: int,
    ) -> None:
        self._llm = llm
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._top_k = top_k
        self._top_n = top_n

    async def rewrite(self, state: QueryState) -> dict:
        if state.attempts == 0:
            prompt = prompts.rewrite_query_prompt(state.question)
        else:
            prompt = prompts.rewrite_retry_prompt(state.question, state.search_query)
        search_query = await self._llm.complete(prompt)
        return {"search_query": search_query, "attempts": state.attempts + 1}

    async def retrieve(self, state: QueryState) -> dict:
        
        documents = await asyncio.to_thread(
            self._retrieve_sync, state.search_query, state.question
        )
        return {"documents": documents}

    def _retrieve_sync(self, search_query: str, question: str) -> list[SearchResult]:
        query_vector = self._embedder.embed_query(search_query)
        candidates = self._store.search(query_vector, self._top_k)
        return self._reranker.rerank(question, candidates, self._top_n)

    async def grade(self, state: QueryState) -> dict:
        if not state.documents:
            return {"is_relevant": False}
        context = "\n\n".join(f"[{i}] {doc.text}" for i, doc in enumerate(state.documents))
        grade = await self._llm.extract(
            prompts.grade_prompt(state.question, context), RelevanceGrade
        )
        return {"is_relevant": grade.is_relevant}

    async def generate(self, state: QueryState) -> dict:
        if not state.documents or not state.is_relevant:
            answer = await self._llm.complete(prompts.no_context_prompt(state.question))
            return {"answer": answer}

        context = "\n\n".join(
            f"[{i + 1}] (source: {doc.metadata.get('source')}, "
            f"chunk {doc.metadata.get('chunk_index')})\n{doc.text}"
            for i, doc in enumerate(state.documents)
        )
        answer = await self._llm.complete(prompts.generate_prompt(state.question, context))
        return {"answer": answer}
