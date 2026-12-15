from pydantic import BaseModel


class EndpointTelemetryStats(BaseModel):
    endpoint: str
    request_count: int
    total_tokens: int
    total_cost_usd: float
    avg_latency_ms: float


class TelemetrySummaryResponse(BaseModel):
    total_requests: int
    total_tokens: int
    total_cost_usd: float
    avg_latency_ms: float
    by_endpoint: list[EndpointTelemetryStats]
