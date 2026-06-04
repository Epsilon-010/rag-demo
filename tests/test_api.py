from fastapi.testclient import TestClient

from app.clients.vector_store import SearchResult
from app.config import Settings, get_settings
from app.main import app
from app.routers import ingest as ingest_router
from app.services.query import get_query_service
from app.services.query.state import QueryResult

client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_returns_answer_and_citations():
    class FakeService:
        async def answer_question(self, question: str) -> QueryResult:
            return QueryResult(
                answer="The office is on the 3rd floor.",
                documents=[
                    SearchResult(
                        text="The office is on the 3rd floor.",
                        score=0.8,
                        metadata={"source": "guide.pdf", "chunk_index": 1},
                    )
                ],
                search_query="office location",
                attempts=1,
                found_relevant=True,
            )

    app.dependency_overrides[get_query_service] = lambda: FakeService()
    try:
        response = client.post("/query", json={"question": "where is the office?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The office is on the 3rd floor."
    assert body["found_relevant"] is True
    assert body["search_query"] == "office location"
    assert body["citations"][0]["source"] == "guide.pdf"


def test_query_rejects_empty_question():
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422


def test_ingest_rejects_non_pdf():
    response = client.post(
        "/ingest", files={"files": ("notes.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 400


def test_ingest_accepts_multiple_pdfs_and_enqueues_jobs(monkeypatch, tmp_path):
    class FakeTask:
        id = "job-123"

    monkeypatch.setattr(
        ingest_router.ingest_document_task, "delay", lambda *args, **kwargs: FakeTask()
    )
    app.dependency_overrides[get_settings] = lambda: Settings(upload_dir=str(tmp_path))
    try:
        response = client.post(
            "/ingest",
            files=[
                ("files", ("a.pdf", b"%PDF-1.4", "application/pdf")),
                ("files", ("b.pdf", b"%PDF-1.4", "application/pdf")),
            ],
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 202
    body = response.json()
    assert len(body) == 2
    assert body[0]["job_id"] == "job-123"
    assert {item["filename"] for item in body} == {"a.pdf", "b.pdf"}
