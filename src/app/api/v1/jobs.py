from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.api.deps import enforce_rate_limit
from app.core.logging import request_id_ctx
from app.schemas.documents import DocumentIngestRequest
from app.schemas.jobs import JobAcceptedResponse, JobStatusResponse, QueueStatsResponse
from app.services.documents import InvalidDocumentError
from app.services.jobs import (
    enqueue_file_ingestion_job,
    enqueue_text_ingestion_job,
    get_job_status,
    get_queue_stats,
)

router = APIRouter(prefix="/jobs", tags=["jobs"])

ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".md", ".txt"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def _require_redis(request: Request) -> Redis:
    redis_client: Redis | None = getattr(request.app.state, "redis_client", None)
    if redis_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis job queue is not configured.",
        )
    return redis_client


@router.post(
    "/documents",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def enqueue_document_job(
    payload: DocumentIngestRequest,
    request: Request,
    response: Response,
) -> JobAcceptedResponse:
    redis_client = _require_redis(request)
    try:
        state = await enqueue_text_ingestion_job(
            redis_client,
            title=payload.title,
            content=payload.content,
            source=payload.source,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except RedisError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Job queue backend is temporarily unavailable.",
        ) from exc

    status_url = f"/api/v1/jobs/{state.job_id}"
    response.headers["Location"] = status_url
    return JobAcceptedResponse(
        request_id=request_id_ctx.get(),
        job_id=state.job_id,
        status=state.status,
        status_url=status_url,
        queued_at=state.queued_at,
    )


@router.post(
    "/documents/upload",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def enqueue_document_upload_job(
    request: Request,
    response: Response,
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str | None, Form()] = None,
    chunk_size: Annotated[int, Form(ge=100, le=8000)] = 1000,
    chunk_overlap: Annotated[int, Form(ge=0, le=2000)] = 150,
) -> JobAcceptedResponse:
    if chunk_overlap >= chunk_size:
        raise InvalidDocumentError("chunk_overlap must be smaller than chunk_size.")

    filename = file.filename or "upload.txt"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise InvalidDocumentError(
            f"Unsupported file extension '{ext or '<none>'}'. Allowed: .pdf, .md, .txt."
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise InvalidDocumentError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Uploaded file exceeds maximum 10 MB limit.",
        )

    redis_client = _require_redis(request)
    try:
        state = await enqueue_file_ingestion_job(
            redis_client,
            filename=filename,
            raw_bytes=raw_bytes,
            title=title,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except RedisError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Job queue backend is temporarily unavailable.",
        ) from exc

    status_url = f"/api/v1/jobs/{state.job_id}"
    response.headers["Location"] = status_url
    return JobAcceptedResponse(
        request_id=request_id_ctx.get(),
        job_id=state.job_id,
        status=state.status,
        status_url=status_url,
        queued_at=state.queued_at,
    )


@router.get("/queue/stats", response_model=QueueStatsResponse)
async def read_queue_stats(request: Request) -> QueueStatsResponse:
    redis_client = _require_redis(request)
    try:
        return await get_queue_stats(redis_client)
    except RedisError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Job queue backend is temporarily unavailable.",
        ) from exc


@router.get("/{job_id}", response_model=JobStatusResponse)
async def read_job_status(job_id: str, request: Request) -> JobStatusResponse:
    redis_client = _require_redis(request)
    try:
        state = await get_job_status(redis_client, job_id)
    except RedisError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Job queue backend is temporarily unavailable.",
        ) from exc

    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found or expired.",
        )
    return state
