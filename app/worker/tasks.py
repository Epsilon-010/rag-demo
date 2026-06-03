import asyncio

from app.services.ingest_service import get_ingest_service
from app.worker.celery_app import celery_app


@celery_app.task(bind=True, name="ingest_document")
def ingest_document_task(self, file_path: str, source_name: str) -> dict:
    def report(stage: str) -> None:
        self.update_state(state=stage, meta={"source": source_name})

    service = get_ingest_service()
    result = asyncio.run(service.ingest_file(file_path, source_name, on_progress=report))
    return result.model_dump()
