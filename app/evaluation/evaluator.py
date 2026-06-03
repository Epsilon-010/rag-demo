import asyncio

from pydantic import BaseModel

from app.evaluation import metrics
from app.evaluation.dataset import EvalSample
from app.evaluation.metrics import Judge


class SampleResult(BaseModel):
    question: str
    answer: str
    found_relevant: bool
    faithfulness: float
    answer_relevance: float
    context_relevance: float
    retrieval_hit: bool | None = None


class EvalReport(BaseModel):
    samples: list[SampleResult]
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_context_relevance: float
    retrieval_hit_rate: float | None = None


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


class Evaluator:
    def __init__(self, query_service, judge: Judge) -> None:
        self._service = query_service
        self._judge = judge

    async def evaluate_sample(self, sample: EvalSample) -> SampleResult:
        result = await self._service.answer_question(sample.question)
        contexts = [doc.text for doc in result.documents]
        sources = [str(doc.metadata.get("source")) for doc in result.documents]

        faith = await metrics.faithfulness(self._judge, result.answer, contexts)
        relevance = await metrics.answer_relevance(self._judge, sample.question, result.answer)
        context = await metrics.context_relevance(self._judge, sample.question, contexts)
        hit = (
            metrics.retrieval_hit(sample.expected_source, sources)
            if sample.expected_source is not None
            else None
        )

        return SampleResult(
            question=sample.question,
            answer=result.answer,
            found_relevant=result.found_relevant,
            faithfulness=faith,
            answer_relevance=relevance,
            context_relevance=context,
            retrieval_hit=hit,
        )

    async def evaluate(self, samples: list[EvalSample]) -> EvalReport:
        results = await asyncio.gather(*(self.evaluate_sample(s) for s in samples))
        hits = [r.retrieval_hit for r in results if r.retrieval_hit is not None]
        return EvalReport(
            samples=list(results),
            avg_faithfulness=_average([r.faithfulness for r in results]),
            avg_answer_relevance=_average([r.answer_relevance for r in results]),
            avg_context_relevance=_average([r.context_relevance for r in results]),
            retrieval_hit_rate=(
                _average([1.0 if h else 0.0 for h in hits]) if hits else None
            ),
        )
