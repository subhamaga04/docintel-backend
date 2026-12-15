import logging

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.request_log import RequestLog
from app.schemas.telemetry import EndpointTelemetryStats, TelemetrySummaryResponse

logger = logging.getLogger("app.telemetry")


async def record_request_log(
    session: AsyncSession | None,
    *,
    request_id: str,
    endpoint: str,
    model: str,
    status_code: int,
    attempts: int,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    estimated_cost_usd: float,
    latency_ms: float,
    ttft_ms: float | None = None,
    error_code: str | None = None,
) -> None:
    """Persists a single LLM request telemetry row; fails open if DB write errors."""
    if session is None:
        return

    entry = RequestLog(
        request_id=request_id,
        endpoint=endpoint,
        model=model,
        status_code=status_code,
        attempts=attempts,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost_usd,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
        error_code=error_code,
    )
    try:
        session.add(entry)
        await session.commit()
    except Exception as exc:
        await session.rollback()
        logger.warning(
            "telemetry_write_failed",
            extra={
                "extra_fields": {
                    "endpoint": endpoint,
                    "error_type": type(exc).__name__,
                }
            },
        )


async def get_telemetry_summary(session: AsyncSession) -> TelemetrySummaryResponse:
    """Aggregates request volume, token usage, cost, and average latency across endpoints."""
    stmt = (
        select(
            RequestLog.endpoint,
            func.count(RequestLog.id).label("request_count"),
            func.coalesce(func.sum(RequestLog.total_tokens), 0).label("total_tokens"),
            func.coalesce(func.sum(RequestLog.estimated_cost_usd), 0.0).label("total_cost_usd"),
            func.coalesce(func.avg(RequestLog.latency_ms), 0.0).label("avg_latency_ms"),
        )
        .group_by(RequestLog.endpoint)
        .order_by(RequestLog.endpoint)
    )
    rows = (await session.execute(stmt)).all()

    by_endpoint: list[EndpointTelemetryStats] = []
    total_requests = 0
    total_tokens = 0
    total_cost_usd = 0.0
    weighted_latency_sum = 0.0

    for row in rows:
        count = int(row.request_count)
        tokens = int(row.total_tokens)
        cost = float(row.total_cost_usd)
        avg_lat = float(row.avg_latency_ms)

        total_requests += count
        total_tokens += tokens
        total_cost_usd += cost
        weighted_latency_sum += avg_lat * count

        by_endpoint.append(
            EndpointTelemetryStats(
                endpoint=row.endpoint,
                request_count=count,
                total_tokens=tokens,
                total_cost_usd=round(cost, 8),
                avg_latency_ms=round(avg_lat, 2),
            )
        )

    overall_avg_latency = (
        round(weighted_latency_sum / total_requests, 2) if total_requests > 0 else 0.0
    )

    return TelemetrySummaryResponse(
        total_requests=total_requests,
        total_tokens=total_tokens,
        total_cost_usd=round(total_cost_usd, 8),
        avg_latency_ms=overall_avg_latency,
        by_endpoint=by_endpoint,
    )
