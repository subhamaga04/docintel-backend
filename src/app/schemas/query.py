from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.common import TimingMetrics, UsageMetrics
from app.schemas.search import SearchMode


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_limit: int = Field(default=30, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    mode: SearchMode = SearchMode.HYBRID
    document_ids: list[UUID] | None = Field(default=None, max_length=50)
    vector_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    keyword_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    max_context_chars: int = Field(default=3200, ge=200, le=12000)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=512, ge=32, le=2048)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_hybrid_weights(self) -> "QueryRequest":
        if (
            self.mode == SearchMode.HYBRID
            and self.vector_weight == 0.0
            and self.keyword_weight == 0.0
        ):
            raise ValueError("At least one of vector_weight or keyword_weight must be positive.")
        return self


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(..., ge=1)
    chunk_id: UUID
    document_id: UUID
    document_title: str
    chunk_index: int
    snippet: str
    rrf_score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    model: str
    question: str
    answer: str
    abstained: bool
    mode: SearchMode
    degraded_to_keyword: bool = False
    citations: list[Citation]
    cited_indices: list[int]
    retrieval_latency_ms: float
    usage: UsageMetrics
    timing: TimingMetrics


class QueryStreamCitationsEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["citations"] = "citations"
    request_id: str
    mode: SearchMode
    degraded_to_keyword: bool = False
    retrieval_latency_ms: float
    citations: list[Citation]


class QueryStreamDoneEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["done"] = "done"
    request_id: str
    model: str
    abstained: bool
    cited_indices: list[int]
    retrieval_latency_ms: float
    usage: UsageMetrics
    timing: TimingMetrics
