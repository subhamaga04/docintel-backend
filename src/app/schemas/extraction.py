from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.common import TimingMetrics, UsageMetrics

SentimentType = Literal["positive", "neutral", "negative", "mixed"]
EntityType = Literal["person", "organization", "technology", "date", "metric", "other"]
PriorityType = Literal["low", "medium", "high"]


class EntityItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Exact entity name mentioned in the source text.")
    entity_type: EntityType = Field(..., description="Category of the entity.")

    @field_validator("name")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Entity name must not be empty.")
        return cleaned


class ActionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(..., description="Concrete action or follow-up mentioned in the text.")
    owner: str | None = Field(
        default=None,
        description="Person or team responsible, or null if unspecified.",
    )
    priority: PriorityType = Field(..., description="Urgency inferred from the text.")

    @field_validator("task")
    @classmethod
    def _strip_task(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Action item task must not be empty.")
        return cleaned


class DocumentExtraction(BaseModel):
    """Structured document payload enforced via Gemini constrained decoding + Pydantic v2."""

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(
        ...,
        description="Brief evidence-backed justification before assigning summary and sentiment.",
    )
    summary: str = Field(
        ...,
        description="Concise 1-2 sentence summary grounded strictly in the input text.",
    )
    sentiment: SentimentType = Field(..., description="Overall tone of the document.")
    key_entities: list[EntityItem] = Field(
        default_factory=list,
        description="Important people, organizations, technologies, dates, or metrics.",
    )
    action_items: list[ActionItem] = Field(
        default_factory=list,
        description="Explicit next steps or tasks; empty list if none exist.",
    )

    @field_validator("reasoning", "summary")
    @classmethod
    def _strip_text_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=10, max_length=12_000)
    focus: str | None = Field(default=None, max_length=500)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=64, le=4096)

    @field_validator("text")
    @classmethod
    def _strip_input(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("Input text must contain at least 10 non-whitespace characters.")
        return cleaned


class ExtractResponse(BaseModel):
    request_id: str
    model: str
    attempts: int = Field(..., ge=1)
    extraction: DocumentExtraction
    usage: UsageMetrics
    timing: TimingMetrics
