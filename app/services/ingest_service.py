import uuid
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from app.clients.document_parser import DocumentParser, get_document_parser
from app.clients.embeddings import EmbeddingModel, get_embedding_model
from app.clients.vector_store import ChunkRecord, VectorStore, get_vector_store


class IngestResult(BaseModel):
    source: str
    chunks_indexed: int


ProgressCallback = Callable[[str], None]


class IngestService:
    def __init__(
        self,
        parser: DocumentParser,
        embedder: EmbeddingModel,
        store: VectorStore,
    ) -> None:
        self._parser = parser
        self._embedder = embedder
        self._store = store

    async def ingest_file(
        self,
        file_path: str,
        source_name: str,
        on_progress: ProgressCallback | None = None,
    ) -> IngestResult:
        def report(stage: str) -> None:
            if on_progress is not None:
                on_progress(stage)

        report("PARSING")
        content = Path(file_path).read_bytes()
        chunks = await self._parser.parse(content, source_name)
        if not chunks:
            return IngestResult(source=source_name, chunks_indexed=0)

        report("EMBEDDING")
        vectors = self._embedder.embed_documents([chunk.text for chunk in chunks])

        report("STORING")
        records = [
            ChunkRecord(
                id=str(uuid.uuid4()),
                text=chunk.text,
                embedding=vector,
                metadata=chunk.metadata,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._store.ensure_collection()
        self._store.upsert(records)

        return IngestResult(source=source_name, chunks_indexed=len(records))


def get_ingest_service() -> IngestService:
    return IngestService(
        parser=get_document_parser(),
        embedder=get_embedding_model(),
        store=get_vector_store(),
    )
