from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1, max_length=500_000)
    source: str = Field(default="api", min_length=1, max_length=100)
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)

    @field_validator("title", "content", "source")
    @classmethod
    def reject_blank_strings(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ChunkPreview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_index: int
    content: str
    token_count: int
    has_embedding: bool = False


class DocumentIngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    document_id: UUID
    title: str
    content_hash: str
    chunk_count: int
    embedded_chunk_count: int = 0
    deduplicated: bool
    created_at: datetime


class DocumentEmbedResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    document_id: UUID
    embedding_model: str
    dimensions: int
    total_chunks: int
    newly_embedded: int
    total_embedded: int


class DocumentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    title: str
    content_hash: str
    chunk_count: int
    created_at: datetime


class DocumentDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    title: str
    content_hash: str
    chunk_count: int
    created_at: datetime
    chunks: list[ChunkPreview]


class DocumentListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int
    documents: list[DocumentSummary]
