from celery import Celery
from celery.signals import worker_process_init

from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "rag",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.worker.tasks"],
)

celery_app.conf.update(
    task_track_started=True,
    result_expires=3600,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
)


@worker_process_init.connect
def _preload_models(**_kwargs) -> None:
    # Load the models once when each worker process starts, so the first task
    # is not slowed down by model loading.
    from app.services.ingest_service import get_ingest_service

    get_ingest_service()
