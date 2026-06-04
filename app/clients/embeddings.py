from functools import lru_cache

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from app.config import get_settings


@lru_cache
def get_text_embedder() -> HuggingFaceEmbedding:
    settings = get_settings()
    return HuggingFaceEmbedding(
        model_name=settings.embedding_model_name,
        text_instruction=settings.embedding_passage_prefix,
        query_instruction=settings.embedding_query_prefix,
        normalize=True,
    )


class EmbeddingModel:
    def __init__(self, embedder: HuggingFaceEmbedding) -> None:
        self._embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.get_text_embedding_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embedder.get_query_embedding(text)


@lru_cache
def get_embedding_model() -> EmbeddingModel:
    return EmbeddingModel(get_text_embedder())
