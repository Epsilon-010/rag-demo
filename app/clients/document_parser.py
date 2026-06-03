from functools import lru_cache
from typing import Any

from llama_cloud import AsyncLlamaCloud
from llama_index.core import Document
from llama_index.core.node_parser import (
    NodeParser,
    SemanticSplitterNodeParser,
    SentenceSplitter,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from pydantic import BaseModel

from app.config import Settings, get_settings


class ParsedChunk(BaseModel):
    text: str
    metadata: dict[str, Any]


def _build_splitter(settings: Settings) -> NodeParser:
    if settings.chunking_strategy == "semantic":
        embed_model = HuggingFaceEmbedding(
            model_name=settings.embedding_model_name,
            text_instruction=settings.embedding_passage_prefix,
            query_instruction=settings.embedding_query_prefix,
            normalize=True,
        )
        return SemanticSplitterNodeParser(
            embed_model=embed_model,
            buffer_size=1,
            breakpoint_percentile_threshold=settings.semantic_breakpoint_percentile,
        )
    return SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


class DocumentParser:
    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.llama_parse_api_key.get_secret_value()
        self._tier = settings.llama_parse_tier
        self._version = settings.llama_parse_version
        self._splitter = _build_splitter(settings)

    async def parse(self, content: bytes, source_name: str) -> list[ParsedChunk]:
        client = AsyncLlamaCloud(api_key=self._api_key)
        try:
            file_obj = await client.files.create(file=(source_name, content), purpose="parse")
            result = await client.parsing.parse(
                file_id=file_obj.id,
                tier=self._tier,
                version=self._version,
                expand=["markdown_full"],
            )
        finally:
            await client.close()

        markdown = result.markdown_full or result.text_full or ""
        if not markdown.strip():
            return []

        document = Document(text=markdown, metadata={"source": source_name})
        nodes = self._splitter.get_nodes_from_documents([document])

        return [
            ParsedChunk(
                text=node.get_content(),
                metadata={"source": source_name, "chunk_index": index},
            )
            for index, node in enumerate(nodes)
        ]


@lru_cache
def get_document_parser() -> DocumentParser:
    return DocumentParser(get_settings())
