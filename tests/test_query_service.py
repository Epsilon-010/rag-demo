from app.clients.vector_store import SearchResult
from app.config import get_settings
from app.services.query.graph import build_query_graph
from app.services.query.nodes import QueryNodes
from app.services.query.service import QueryService
from app.services.query.state import RelevanceGrade


class FakeLLM:
    def __init__(self, grades: list[RelevanceGrade]) -> None:
        self._grades = grades
        self._grade_index = 0

    async def complete(self, prompt: str) -> str:
        if "assistant" in prompt or "do not have enough" in prompt:
            return "generated answer"
        return "rewritten query"

    async def extract(self, prompt: str, schema):
        grade = self._grades[min(self._grade_index, len(self._grades) - 1)]
        self._grade_index += 1
        return grade


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeStore:
    def __init__(self, results: list[SearchResult]) -> None:
        self._results = results
        self.search_calls = 0

    def search(self, query_vector: list[float], top_k: int) -> list[SearchResult]:
        self.search_calls += 1
        return self._results


class FakeReranker:
    def rerank(self, query, candidates, top_n=None):
        return candidates[: (top_n or len(candidates))]


def _build(grades, results):
    settings = get_settings()
    store = FakeStore(results)
    nodes = QueryNodes(
        llm=FakeLLM(grades),
        embedder=FakeEmbedder(),
        store=store,
        reranker=FakeReranker(),
        top_k=settings.retrieval_top_k,
        top_n=settings.rerank_top_n,
    )
    graph = build_query_graph(nodes, settings.max_query_rewrites)
    return QueryService(graph), store


async def test_happy_path_answers_with_citations():
    docs = [
        SearchResult(
            text="The office is on the 3rd floor.",
            score=0.9,
            metadata={"source": "guide.pdf", "chunk_index": 7},
        )
    ]
    service, _ = _build([RelevanceGrade(is_relevant=True)], docs)

    result = await service.answer_question("where is it?")

    assert result.found_relevant is True
    assert result.attempts == 1
    assert result.answer == "generated answer"
    assert len(result.documents) == 1
    assert result.documents[0].metadata["source"] == "guide.pdf"


async def test_corrective_loop_retries_and_gives_up():
    docs = [
        SearchResult(text="irrelevant content", score=0.1,
                     metadata={"source": "x.pdf", "chunk_index": 0})
    ]
    service, store = _build([RelevanceGrade(is_relevant=False)], docs)

    result = await service.answer_question("impossible question")

    assert result.found_relevant is False
    assert result.attempts == 2
    assert store.search_calls == 2
    assert result.documents == []
    assert result.answer
