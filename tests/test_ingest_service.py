from app.clients.document_parser import ParsedChunk
from app.clients.vector_store import ChunkRecord
from app.services.ingest_service import IngestService


class FakeParser:
    async def parse(self, content: bytes, source_name: str) -> list[ParsedChunk]:
        return [
            ParsedChunk(text="first chunk", metadata={"source": source_name, "chunk_index": 0}),
            ParsedChunk(text="second chunk", metadata={"source": source_name, "chunk_index": 1}),
        ]


class FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeStore:
    def __init__(self) -> None:
        self.ensured = False
        self.records: list[ChunkRecord] = []

    def ensure_collection(self) -> None:
        self.ensured = True

    def upsert(self, records: list[ChunkRecord]) -> None:
        self.records.extend(records)


async def test_ingest_file_indexes_all_chunks(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF test content")

    store = FakeStore()
    stages: list[str] = []
    service = IngestService(parser=FakeParser(), embedder=FakeEmbedder(), store=store)

    result = await service.ingest_file(str(pdf), "doc.pdf", on_progress=stages.append)

    assert result.chunks_indexed == 2
    assert result.source == "doc.pdf"
    assert store.ensured is True
    assert len(store.records) == 2
    assert store.records[0].text == "first chunk"
    assert store.records[0].embedding == [0.1, 0.2, 0.3]
    assert store.records[0].metadata["chunk_index"] == 0
    assert stages == ["PARSING", "EMBEDDING", "STORING"]


async def test_ingest_file_empty_document_indexes_nothing(tmp_path):
    pdf = tmp_path / "empty.pdf"
    pdf.write_bytes(b"%PDF")

    class EmptyParser:
        async def parse(self, content: bytes, source_name: str) -> list[ParsedChunk]:
            return []

    store = FakeStore()
    service = IngestService(parser=EmptyParser(), embedder=FakeEmbedder(), store=store)

    result = await service.ingest_file(str(pdf), "empty.pdf")

    assert result.chunks_indexed == 0
    assert store.records == []
