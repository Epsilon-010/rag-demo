from typing import Protocol, TypeVar

from pydantic import BaseModel, Field

ModelT = TypeVar("ModelT", bound=BaseModel)


class Judge(Protocol):
    async def extract(self, prompt: str, schema: type[ModelT]) -> ModelT: ...


class ClaimVerdict(BaseModel):
    claim: str
    supported: bool


class FaithfulnessVerdict(BaseModel):
    claims: list[ClaimVerdict]


class RelevanceRating(BaseModel):
    rating: int = Field(ge=1, le=5)
    reason: str = ""


class ContextRelevanceVerdict(BaseModel):
    relevant_indices: list[int]


async def faithfulness(judge: Judge, answer: str, contexts: list[str]) -> float:
    if not answer.strip() or not contexts:
        return 0.0
    context = "\n\n".join(contexts)
    prompt = (
        "Break the ANSWER into individual factual claims. For each claim, decide "
        "whether it is supported by the CONTEXT.\n\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )
    verdict = await judge.extract(prompt, FaithfulnessVerdict)
    if not verdict.claims:
        return 1.0
    supported = sum(1 for claim in verdict.claims if claim.supported)
    return supported / len(verdict.claims)


async def answer_relevance(judge: Judge, question: str, answer: str) -> float:
    if not answer.strip():
        return 0.0
    prompt = (
        "Rate from 1 to 5 how well the ANSWER addresses the QUESTION "
        "(5 = fully answers it, 1 = unrelated).\n\n"
        f"QUESTION: {question}\n\nANSWER: {answer}"
    )
    rating = await judge.extract(prompt, RelevanceRating)
    return (rating.rating - 1) / 4


async def context_relevance(judge: Judge, question: str, contexts: list[str]) -> float:
    if not contexts:
        return 0.0
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(contexts))
    prompt = (
        "Given the QUESTION and the numbered PASSAGES, return the indices of the "
        "passages that are relevant to answering the question.\n\n"
        f"QUESTION: {question}\n\nPASSAGES:\n{numbered}"
    )
    verdict = await judge.extract(prompt, ContextRelevanceVerdict)
    valid = {i for i in verdict.relevant_indices if 0 <= i < len(contexts)}
    return len(valid) / len(contexts)


def retrieval_hit(expected_source: str, retrieved_sources: list[str]) -> bool:
    return expected_source in retrieved_sources
