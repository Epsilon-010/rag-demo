from app.clients.vector_store import SearchResult
from app.evaluation.dataset import EvalSample
from app.evaluation.evaluator import Evaluator
from app.evaluation.metrics import (
    ClaimVerdict,
    ContextRelevanceVerdict,
    FaithfulnessVerdict,
    RelevanceRating,
    answer_relevance,
    context_relevance,
    faithfulness,
    retrieval_hit,
)
from app.services.query.state import QueryResult


class FakeJudge:
    def __init__(self, mapping: dict) -> None:
        self._mapping = mapping

    async def extract(self, prompt: str, schema):
        return self._mapping[schema]


async def test_faithfulness_is_supported_ratio():
    judge = FakeJudge(
        {
            FaithfulnessVerdict: FaithfulnessVerdict(
                claims=[
                    ClaimVerdict(claim="a", supported=True),
                    ClaimVerdict(claim="b", supported=False),
                ]
            )
        }
    )
    assert await faithfulness(judge, "an answer", ["context"]) == 0.5


async def test_faithfulness_zero_without_context():
    judge = FakeJudge({})
    assert await faithfulness(judge, "an answer", []) == 0.0


async def test_answer_relevance_normalizes_rating():
    judge = FakeJudge({RelevanceRating: RelevanceRating(rating=5)})
    assert await answer_relevance(judge, "q", "a") == 1.0


async def test_context_relevance_fraction():
    judge = FakeJudge({ContextRelevanceVerdict: ContextRelevanceVerdict(relevant_indices=[0])})
    assert await context_relevance(judge, "q", ["c0", "c1"]) == 0.5


def test_retrieval_hit():
    assert retrieval_hit("a.pdf", ["a.pdf", "b.pdf"]) is True
    assert retrieval_hit("z.pdf", ["a.pdf"]) is False


class FakeService:
    async def answer_question(self, question: str) -> QueryResult:
        return QueryResult(
            answer="answer",
            documents=[
                SearchResult(text="ctx", score=0.9, metadata={"source": "a.pdf", "chunk_index": 0})
            ],
            search_query="q",
            attempts=1,
            found_relevant=True,
        )


async def test_evaluator_aggregates_metrics():
    judge = FakeJudge(
        {
            FaithfulnessVerdict: FaithfulnessVerdict(
                claims=[ClaimVerdict(claim="x", supported=True)]
            ),
            RelevanceRating: RelevanceRating(rating=5),
            ContextRelevanceVerdict: ContextRelevanceVerdict(relevant_indices=[0]),
        }
    )
    evaluator = Evaluator(FakeService(), judge)

    report = await evaluator.evaluate([EvalSample(question="q", expected_source="a.pdf")])

    assert report.avg_faithfulness == 1.0
    assert report.avg_answer_relevance == 1.0
    assert report.avg_context_relevance == 1.0
    assert report.retrieval_hit_rate == 1.0
    assert report.samples[0].retrieval_hit is True
