from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.clients.vector_store import SearchResult
from app.config import Settings, get_settings


class Reranker:
    def __init__(self, settings: Settings) -> None:
        self._model = CrossEncoder(settings.reranker_model_name)
        self._default_top_n = settings.rerank_top_n

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_n: int | None = None,
    ) -> list[SearchResult]:
        if not candidates:
            return []
        pairs = [(query, candidate.text) for candidate in candidates]
        scores = self._model.predict(pairs)
        reranked = sorted(
            (
                candidate.model_copy(update={"score": float(score)})
                for candidate, score in zip(candidates, scores, strict=True)
            ),
            key=lambda result: result.score,
            reverse=True,
        )
        limit = top_n if top_n is not None else self._default_top_n
        return reranked[:limit]


@lru_cache
def get_reranker() -> Reranker:
    return Reranker(get_settings())
