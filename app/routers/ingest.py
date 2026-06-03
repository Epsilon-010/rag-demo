import uuid
from pathlib import Path

from celery.result import AsyncResult
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from app.config import Settings, get_settings
from app.limiter import limiter
from app.schemas import IngestEnqueuedResponse, JobStatusResponse
from app.worker.celery_app import celery_app
from app.worker.tasks import ingest_document_task

router = APIRouter(prefix="/ingest", tags=["ingest"])
settings = get_settings()


@router.post("", response_model=IngestEnqueuedResponse, status_code=status.HTTP_202_ACCEPTED)
@limiter.limit(settings.rate_limit_ingest)
async def ingest_document(
    request: Request,
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> IngestEnqueuedResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted.",
        )

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    stored_path = upload_dir / f"{uuid.uuid4().hex}_{file.filename}"
    content = await file.read()
    stored_path.write_bytes(content)

    task = ingest_document_task.delay(str(stored_path), file.filename)
    return IngestEnqueuedResponse(job_id=task.id, status="queued", filename=file.filename)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str) -> JobStatusResponse:
    result = AsyncResult(job_id, app=celery_app)
    detail: dict | str | None
    if result.successful():
        detail = result.result
    elif result.failed():
        detail = str(result.info)
    else:
        detail = result.info if isinstance(result.info, dict) else None
    return JobStatusResponse(job_id=job_id, status=result.state, detail=detail)
