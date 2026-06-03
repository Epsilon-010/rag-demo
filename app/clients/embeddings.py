from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings


class EmbeddingModel:
    def __init__(self, settings: Settings) -> None:
        self._model = SentenceTransformer(settings.embedding_model_name)
        self._passage_prefix = settings.embedding_passage_prefix
        self._query_prefix = settings.embedding_query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"{self._passage_prefix}{text}" for text in texts]
        vectors = self._model.encode(prefixed, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(f"{self._query_prefix}{text}", normalize_embeddings=True)
        return vector.tolist()


@lru_cache
def get_embedding_model() -> EmbeddingModel:
    return EmbeddingModel(get_settings())
