from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobAcceptedResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    job_id: str
    status: JobStatus
    status_url: str
    queued_at: datetime


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: JobStatus
    title: str
    source: str | None = None
    queued_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    document_id: UUID | None = None
    chunk_count: int | None = None
    embedded_chunk_count: int | None = None
    deduplicated: bool | None = None
    latency_ms: float | None = None
    error: str | None = None


class QueueStatsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queued_count: int
    processing_count: int
