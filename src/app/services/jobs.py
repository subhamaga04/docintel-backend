import asyncio
import base64
import json
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.schemas.jobs import JobStatus, JobStatusResponse, QueueStatsResponse
from app.services.documents import InvalidDocumentError, ingest_document
from app.services.embeddings import GeminiEmbeddingClient
from app.services.parser import DocumentParseError, extract_text_from_bytes

logger = logging.getLogger("app.jobs")

INGESTION_QUEUE_KEY = "docintel:jobs:ingest:queue"
INGESTION_PROCESSING_KEY = "docintel:jobs:ingest:processing"
JOB_STATE_PREFIX = "docintel:jobs:state:"
JOB_PAYLOAD_PREFIX = "docintel:jobs:payload:"
DEFAULT_JOB_TTL_S = 86400  # 24 hours


def _state_key(job_id: str) -> str:
    return f"{JOB_STATE_PREFIX}{job_id}"


def _payload_key(job_id: str) -> str:
    return f"{JOB_PAYLOAD_PREFIX}{job_id}"


async def _enqueue_job(
    redis_client: Redis,
    *,
    title: str,
    source: str | None,
    payload: dict[str, Any],
    ttl_s: int = DEFAULT_JOB_TTL_S,
) -> JobStatusResponse:
    job_id = uuid.uuid4().hex
    now = datetime.now(UTC)

    state = JobStatusResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        title=title[:255],
        source=source[:512] if source else None,
        queued_at=now,
    )

    pipe = redis_client.pipeline(transaction=True)
    pipe.set(_state_key(job_id), state.model_dump_json(), ex=ttl_s)
    pipe.set(_payload_key(job_id), json.dumps(payload), ex=ttl_s)
    pipe.lpush(INGESTION_QUEUE_KEY, job_id)
    await pipe.execute()

    return state


async def enqueue_text_ingestion_job(
    redis_client: Redis,
    *,
    title: str,
    content: str,
    source: str | None,
    chunk_size: int,
    chunk_overlap: int,
    ttl_s: int = DEFAULT_JOB_TTL_S,
) -> JobStatusResponse:
    return await _enqueue_job(
        redis_client,
        title=title,
        source=source,
        payload={
            "kind": "text",
            "title": title[:255],
            "content": content,
            "source": source[:512] if source else None,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
        ttl_s=ttl_s,
    )


async def enqueue_file_ingestion_job(
    redis_client: Redis,
    *,
    filename: str,
    raw_bytes: bytes,
    title: str | None,
    chunk_size: int,
    chunk_overlap: int,
    ttl_s: int = DEFAULT_JOB_TTL_S,
) -> JobStatusResponse:
    resolved_title = ((title or filename).strip() or "Untitled Document")[:255]
    source = f"upload:{filename}"[:512]
    encoded = base64.b64encode(raw_bytes).decode("ascii")

    return await _enqueue_job(
        redis_client,
        title=resolved_title,
        source=source,
        payload={
            "kind": "file",
            "filename": filename,
            "raw_bytes_b64": encoded,
            "title": resolved_title,
            "source": source,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
        ttl_s=ttl_s,
    )


async def get_job_status(redis_client: Redis, job_id: str) -> JobStatusResponse | None:
    raw = await redis_client.get(_state_key(job_id))
    if raw is None:
        return None
    return JobStatusResponse.model_validate_json(raw)


async def _save_job_state(
    redis_client: Redis,
    state: JobStatusResponse,
    *,
    ttl_s: int = DEFAULT_JOB_TTL_S,
) -> None:
    await redis_client.set(_state_key(state.job_id), state.model_dump_json(), ex=ttl_s)


async def get_queue_stats(redis_client: Redis) -> QueueStatsResponse:
    queued = int(await redis_client.llen(INGESTION_QUEUE_KEY))
    processing = int(await redis_client.llen(INGESTION_PROCESSING_KEY))
    return QueueStatsResponse(queued_count=queued, processing_count=processing)


async def requeue_inflight_jobs(redis_client: Redis) -> int:
    """Moves stranded in-flight jobs from the processing list back to the main queue on startup."""
    recovered = 0
    while True:
        moved = await redis_client.lmove(
            INGESTION_PROCESSING_KEY,
            INGESTION_QUEUE_KEY,
            "RIGHT",
            "LEFT",
        )
        if moved is None:
            break
        recovered += 1
    return recovered


async def pop_next_job_id(redis_client: Redis, *, timeout_s: int = 5) -> str | None:
    """Atomically moves the oldest queued job_id into the processing list."""
    job_id = await redis_client.blmove(
        INGESTION_QUEUE_KEY,
        INGESTION_PROCESSING_KEY,
        timeout=timeout_s,
        src="RIGHT",
        dest="LEFT",
    )
    return str(job_id) if job_id is not None else None


async def process_ingestion_job(
    redis_client: Redis,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    embedding_client: GeminiEmbeddingClient,
    settings: Settings,
    job_id: str,
    ttl_s: int = DEFAULT_JOB_TTL_S,
) -> JobStatusResponse:
    """Executes one queued ingestion job, updates Redis state, and frees payload memory."""
    start = time.perf_counter()
    now = datetime.now(UTC)

    state = await get_job_status(redis_client, job_id)
    if state is None:
        state = JobStatusResponse(
            job_id=job_id,
            status=JobStatus.PROCESSING,
            title="Unknown Document",
            queued_at=now,
        )

    state = state.model_copy(
        update={
            "status": JobStatus.PROCESSING,
            "started_at": now,
            "error": None,
        }
    )
    await _save_job_state(redis_client, state, ttl_s=ttl_s)

    try:
        raw_payload = await redis_client.get(_payload_key(job_id))
        if raw_payload is None:
            raise InvalidDocumentError("Job payload missing or expired before processing.")

        payload = json.loads(raw_payload)
        kind = payload.get("kind")
        if kind == "file":
            raw_bytes = base64.b64decode(payload["raw_bytes_b64"])
            try:
                content = await asyncio.to_thread(
                    extract_text_from_bytes,
                    filename=payload["filename"],
                    raw_bytes=raw_bytes,
                )
            except DocumentParseError as exc:
                raise InvalidDocumentError(str(exc)) from exc
        elif kind == "text":
            content = str(payload["content"])
        else:
            raise InvalidDocumentError(f"Unsupported job payload kind: {kind}")

        active_embedder = embedding_client if settings.embed_on_ingest else None
        async with session_factory() as db_session:
            document, chunk_count, embedded_count, deduplicated = await ingest_document(
                db_session,
                title=payload["title"],
                content=content,
                source=payload.get("source"),
                chunk_size=int(payload["chunk_size"]),
                chunk_overlap=int(payload["chunk_overlap"]),
                embedding_client=active_embedder,
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        state = state.model_copy(
            update={
                "status": JobStatus.COMPLETED,
                "completed_at": datetime.now(UTC),
                "document_id": document.id,
                "chunk_count": chunk_count,
                "embedded_chunk_count": embedded_count,
                "deduplicated": deduplicated,
                "latency_ms": elapsed_ms,
            }
        )
        await _save_job_state(redis_client, state, ttl_s=ttl_s)
        logger.info(
            "ingestion_job_completed",
            extra={
                "extra_fields": {
                    "job_id": job_id,
                    "document_id": str(document.id),
                    "chunk_count": chunk_count,
                    "latency_ms": elapsed_ms,
                }
            },
        )
        return state
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        state = state.model_copy(
            update={
                "status": JobStatus.FAILED,
                "completed_at": datetime.now(UTC),
                "latency_ms": elapsed_ms,
                "error": str(exc)[:500],
            }
        )
        await _save_job_state(redis_client, state, ttl_s=ttl_s)
        logger.warning(
            "ingestion_job_failed",
            extra={"extra_fields": {"job_id": job_id, "error": str(exc)[:300]}},
        )
        return state
    finally:
        await redis_client.delete(_payload_key(job_id))
        await redis_client.lrem(INGESTION_PROCESSING_KEY, 1, job_id)
