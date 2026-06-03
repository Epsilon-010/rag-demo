from functools import lru_cache
from typing import TypeVar

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from app.config import Settings, get_settings

ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._client = AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value())
        self._model = settings.llm_model
        self._max_tokens = settings.llm_max_tokens
        self._temperature = settings.llm_temperature

    async def complete(self, prompt: str) -> str:
        response = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(
            block.text for block in response.content if block.type == "text"
        ).strip()

    async def extract(self, prompt: str, schema: type[ModelT]) -> ModelT:
        tool_name = "submit_structured_output"
        response = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            tools=[
                {
                    "name": tool_name,
                    "description": "Return the result following the provided schema.",
                    "input_schema": schema.model_json_schema(),
                }
            ],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": prompt}],
        )
        for block in response.content:
            if block.type == "tool_use":
                return schema.model_validate(block.input)
        raise ValueError("The model did not return structured output.")


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient(get_settings())
