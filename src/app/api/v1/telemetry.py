from fastapi import APIRouter, status

from app.api.deps import DBSessionDep
from app.schemas.telemetry import TelemetrySummaryResponse
from app.services.telemetry import get_telemetry_summary

router = APIRouter(prefix="/telemetry", tags=["telemetry"])


@router.get(
    "/summary",
    response_model=TelemetrySummaryResponse,
    status_code=status.HTTP_200_OK,
)
async def telemetry_summary(db_session: DBSessionDep) -> TelemetrySummaryResponse:
    """Returns aggregated request volume, token usage, cost, and latency from Postgres."""
    return await get_telemetry_summary(db_session)
