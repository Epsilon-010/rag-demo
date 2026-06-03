import os

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test")
os.environ.setdefault("LLAMA_PARSE_API_KEY", "llx-test")

from app.limiter import limiter  # noqa: E402

limiter.enabled = False
