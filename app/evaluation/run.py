import asyncio
import sys
from pathlib import Path

from app.clients.llm import get_llm
from app.evaluation.dataset import load_dataset
from app.evaluation.evaluator import EvalReport, Evaluator
from app.services.query import get_query_service

DEFAULT_DATASET = Path("data/eval/dataset.json")


def _print_report(report: EvalReport) -> None:
    print(f"Samples: {len(report.samples)}")
    print(f"Faithfulness:       {report.avg_faithfulness:.2f}")
    print(f"Answer relevance:   {report.avg_answer_relevance:.2f}")
    print(f"Context relevance:  {report.avg_context_relevance:.2f}")
    if report.retrieval_hit_rate is not None:
        print(f"Retrieval hit rate: {report.retrieval_hit_rate:.2f}")
    print()
    for index, sample in enumerate(report.samples):
        print(f"[{index}] {sample.question}")
        print(
            f"    faithfulness={sample.faithfulness:.2f} "
            f"relevance={sample.answer_relevance:.2f} "
            f"context={sample.context_relevance:.2f}"
        )


async def main(path: Path = DEFAULT_DATASET) -> None:
    samples = load_dataset(path)
    evaluator = Evaluator(get_query_service(), get_llm())
    report = await evaluator.evaluate(samples)
    _print_report(report)


if __name__ == "__main__":
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATASET
    asyncio.run(main(dataset))
