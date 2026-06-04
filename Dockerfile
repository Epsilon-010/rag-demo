
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=300

WORKDIR /app


COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project


COPY app ./app
RUN uv sync --frozen --no-dev



FROM python:3.12-slim-bookworm

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY app ./app


RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data/uploads /app/.cache/huggingface \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
