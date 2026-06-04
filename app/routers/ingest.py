import uuid
from pathlib import Path

from celery.result import AsyncResult
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)

from app.config import Settings, get_settings
from app.limiter import limiter
from app.schemas import IngestEnqueuedResponse, JobStatusResponse
from app.worker.celery_app import celery_app
from app.worker.tasks import ingest_document_task

router = APIRouter(prefix="/ingest", tags=["ingest"])
settings = get_settings()


async def _enqueue_file(file: UploadFile, upload_dir: Path) -> IngestEnqueuedResponse:
    stored_path = upload_dir / f"{uuid.uuid4().hex}_{file.filename}"
    content = await file.read()
    stored_path.write_bytes(content)
    task = ingest_document_task.delay(str(stored_path), file.filename)
    return IngestEnqueuedResponse(job_id=task.id, status="queued", filename=file.filename)


def _job_status(job_id: str) -> JobStatusResponse:
    result = AsyncResult(job_id, app=celery_app)
    detail: dict | str | None
    if result.successful():
        detail = result.result
    elif result.failed():
        detail = str(result.info)
    else:
        detail = result.info if isinstance(result.info, dict) else None
    return JobStatusResponse(job_id=job_id, status=result.state, detail=detail)


@router.post(
    "",
    response_model=list[IngestEnqueuedResponse],
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit(settings.rate_limit_ingest)
async def ingest_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    settings: Settings = Depends(get_settings),
) -> list[IngestEnqueuedResponse]:
    invalid = [
        f.filename for f in files
        if not f.filename or not f.filename.lower().endswith(".pdf")
    ]
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only PDF files are accepted. Invalid: {invalid}",
        )

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    return [await _enqueue_file(file, upload_dir) for file in files]


@router.get("/jobs", response_model=list[JobStatusResponse])
def get_jobs_status(job_ids: list[str] = Query(...)) -> list[JobStatusResponse]:
    return [_job_status(job_id) for job_id in job_ids]


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str) -> JobStatusResponse:
    return _job_status(job_id)
