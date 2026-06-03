import json
from pathlib import Path

from pydantic import BaseModel


class EvalSample(BaseModel):
    question: str
    expected_source: str | None = None


def load_dataset(path: Path) -> list[EvalSample]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalSample(**item) for item in data]
