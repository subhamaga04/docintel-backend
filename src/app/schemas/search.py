from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SearchMode(StrEnum):
    HYBRID = "hybrid"
    VECTOR = "vector"
    KEYWORD = "keyword"


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_limit: int = Field(default=30, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    mode: SearchMode = SearchMode.HYBRID
    document_ids: list[UUID] | None = Field(default=None, max_length=50)
    vector_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    keyword_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    rerank: bool = False
    rerank_candidates: int = Field(default=15, ge=2, le=50)

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_hybrid_weights(self) -> "SearchRequest":
        if (
            self.mode == SearchMode.HYBRID
            and self.vector_weight == 0.0
            and self.keyword_weight == 0.0
        ):
            raise ValueError("At least one of vector_weight or keyword_weight must be positive.")
        return self


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: UUID
    document_id: UUID
    document_title: str
    chunk_index: int
    content: str
    rrf_score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None
    vector_similarity: float | None = None
    keyword_score: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    query: str
    mode: SearchMode
    total_hits: int
    latency_ms: float
    degraded_to_keyword: bool = False
    reranked: bool = False
    hits: list[SearchHit]
