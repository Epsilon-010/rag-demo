from functools import lru_cache
from typing import Any, Protocol

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import Settings, get_settings


class ChunkRecord(BaseModel):
    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any]


class SearchResult(BaseModel):
    text: str
    score: float
    metadata: dict[str, Any]


class VectorStore(Protocol):
    def ensure_collection(self) -> None: ...

    def upsert(self, records: list[ChunkRecord]) -> None: ...

    def search(self, query_vector: list[float], top_k: int) -> list[SearchResult]: ...


class QdrantVectorStore:
    def __init__(self, settings: Settings) -> None:
        self._client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            check_compatibility=False,
        )
        self._collection = settings.qdrant_collection
        self._dimension = settings.embedding_dimension

    def ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dimension, distance=Distance.COSINE),
            )

    def upsert(self, records: list[ChunkRecord]) -> None:
        if not records:
            return
        points = [
            PointStruct(
                id=record.id,
                vector=record.embedding,
                payload={"text": record.text, **record.metadata},
            )
            for record in records
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def search(self, query_vector: list[float], top_k: int) -> list[SearchResult]:
        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        results: list[SearchResult] = []
        for point in response.points:
            payload = point.payload or {}
            metadata = {key: value for key, value in payload.items() if key != "text"}
            results.append(
                SearchResult(text=payload.get("text", ""), score=point.score, metadata=metadata)
            )
        return results


@lru_cache
def get_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(get_settings())
