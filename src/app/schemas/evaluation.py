from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.search import SearchMode


class EvalQueryCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000)
    expected_chunk_ids: list[UUID] = Field(default_factory=list, max_length=50)
    expected_document_ids: list[UUID] = Field(default_factory=list, max_length=50)

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Evaluation query must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def require_ground_truth(self) -> "EvalQueryCase":
        if not self.expected_chunk_ids and not self.expected_document_ids:
            raise ValueError(
                "Each evaluation case must specify at least one "
                "expected_chunk_ids or expected_document_ids."
            )
        return self


class RetrievalEvalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[EvalQueryCase] = Field(..., min_length=1, max_length=100)
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_limit: int = Field(default=30, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    modes: list[SearchMode] = Field(
        default_factory=lambda: [SearchMode.VECTOR, SearchMode.KEYWORD, SearchMode.HYBRID],
        min_length=1,
        max_length=3,
    )
    vector_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    keyword_weight: float = Field(default=1.0, ge=0.0, le=5.0)


class CaseEvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    hit_at_k: bool
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    first_relevant_rank: int | None
    latency_ms: float
    retrieved_chunk_ids: list[UUID]


class ModeEvalSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: SearchMode
    total_queries: int
    hit_rate_at_k: float
    mean_recall_at_k: float
    mrr: float
    mean_ndcg_at_k: float
    avg_latency_ms: float
    p95_latency_ms: float
    cases: list[CaseEvalResult]


class RetrievalEvalResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    top_k: int
    summaries: list[ModeEvalSummary]
    hybrid_vs_vector_mrr_delta: float | None = None
    hybrid_vs_keyword_mrr_delta: float | None = None
