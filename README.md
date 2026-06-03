# RAG API

A retrieval-augmented generation service. You upload PDFs, it indexes them, and
you can ask questions about their content. Answers come back with the passages
they were based on.

Ingestion runs in the background through a task queue, so uploading a large PDF
does not block the request. The query side uses a small LangGraph flow that
rewrites the question, retrieves and re-ranks passages, checks whether they
actually answer the question, and retries with a different query if they do not.

## How it works

Ingestion (`POST /ingest`):

1. The API saves the uploaded PDF and queues a job, returning a job id right away.
2. A Celery worker parses the PDF, splits it into chunks, turns each chunk into an
   embedding, and stores them in Qdrant.
3. You poll `GET /ingest/jobs/{id}` to follow the status.

Query (`POST /query`):

1. Rewrite the question into a search query.
2. Embed it, search Qdrant, and re-rank the results.
3. Ask the model whether the results are relevant. If not, rewrite and try again,
   up to a limit.
4. Write the answer from the selected passages and return it with citations.

## Stack

- FastAPI for the HTTP layer
- Celery and Redis for the background queue
- LlamaParse for PDF parsing, LlamaIndex for chunking
- sentence-transformers for embeddings and re-ranking (run locally)
- Qdrant as the vector database
- Anthropic (Claude) for query rewriting, grading and answering
- LangGraph for the query flow
- uv, Docker and pytest

## Requirements

- Python 3.12 or newer
- Docker (for Qdrant and Redis)
- An Anthropic API key and a LlamaParse (LlamaCloud) API key

## Setup

```bash
cp .env.example .env   # then fill in ANTHROPIC_API_KEY and LLAMA_PARSE_API_KEY
uv sync
```

## Running

### Everything in Docker

```bash
docker compose up --build
```

This starts Qdrant, Redis, the API and the worker. The API is at
http://localhost:8000.

### App outside containers

Start Qdrant and Redis:

```bash
docker compose up -d qdrant redis
```

Start the worker (on Windows add `--pool=solo`):

```bash
uv run celery -A app.worker.celery_app worker --loglevel=info
```

Start the API:

```bash
uv run uvicorn app.main:app --reload
```

## Using it

Open http://localhost:8000/docs for the interactive API.

Upload a PDF:

```bash
curl -F "file=@document.pdf" http://localhost:8000/ingest
```

Check the job:

```bash
curl http://localhost:8000/ingest/jobs/<job_id>
```

Ask a question:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "your question here"}'
```

## Configuration

Settings live in `.env` (see `.env.example`). The ones worth knowing:

- `EMBEDDING_MODEL_NAME` / `EMBEDDING_DIMENSION` — the embedding model. The default
  is a small multilingual model; for better quality switch to `BAAI/bge-m3` with
  dimension `1024`.
- `LLM_MODEL` — the Claude model used in the query flow.
- `CHUNKING_STRATEGY` — `semantic` (default) or `sentence`.
- `MAX_QUERY_REWRITES` — how many times the query flow retries when results are
  not relevant.

The embedding and re-ranking models are downloaded the first time they are used.

## Project layout

```
app/
  config.py        settings
  main.py          app entry point
  schemas.py       request and response models
  limiter.py       rate limiting
  routers/         HTTP endpoints (ingest, query)
  services/        ingest service and the LangGraph query flow
  clients/         external integrations (Qdrant, Claude, models, parser)
  worker/          Celery app and tasks
tests/
```

## Tests

```bash
uv run pytest
```

## Evaluation

There is a small evaluation harness that measures answer quality over a set of
questions, using Claude as a judge. It reports:

- Faithfulness: how much of the answer is supported by the retrieved passages.
- Answer relevance: how well the answer addresses the question.
- Context relevance: how many of the retrieved passages are actually relevant.
- Retrieval hit rate: how often the expected source document was retrieved.

Edit `data/eval/dataset.json` with questions about your own documents, ingest
those documents first, then run:

```bash
uv run python -m app.evaluation.run
```

## Notes

- The query and ingest endpoints are rate limited.
- Uploaded files live on disk and are shared between the API and the worker (a
  shared volume in Docker). For a multi-machine setup this would move to object
  storage such as S3.
