import logging

from fastapi import APIRouter, Request, status

from app.core.database import check_db_health
from app.core.exceptions import DatabaseUnavailableError
from app.core.redis import check_redis_health

logger = logging.getLogger("app.health")

router = APIRouter(tags=["health"])


@router.get("/healthz", status_code=status.HTTP_200_OK)
async def healthz() -> dict[str, str]:
    """Liveness probe: confirms the process and event loop are alive."""
    return {"status": "ok"}


@router.get("/readyz", status_code=status.HTTP_200_OK)
async def readyz(request: Request) -> dict[str, str]:
    """Readiness probe: verifies shared HTTP pool, Postgres (strict), and Redis (fail-open)."""
    http_client = getattr(request.app.state, "http_client", None)
    if http_client is None or http_client.is_closed:
        raise DatabaseUnavailableError("Upstream HTTP client pool is not ready.")

    model = request.app.state.settings.gemini_model

    db_engine = getattr(request.app.state, "db_engine", None)
    if db_engine is None:
        db_status = "unconfigured"
    else:
        try:
            await check_db_health(db_engine)
            db_status = "ok"
        except Exception as exc:
            logger.warning(
                "readiness_db_check_failed",
                extra={"extra_fields": {"error_type": type(exc).__name__}},
            )
            raise DatabaseUnavailableError("Database readiness check failed.") from exc

    redis_client = getattr(request.app.state, "redis_client", None)
    if redis_client is None:
        redis_status = "unconfigured"
    else:
        try:
            await check_redis_health(redis_client)
            redis_status = "ok"
        except Exception as exc:
            logger.warning(
                "readiness_redis_check_failed",
                extra={"extra_fields": {"error_type": type(exc).__name__}},
            )
            redis_status = "degraded"

    return {
        "status": "ready",
        "model": model,
        "database": db_status,
        "redis": redis_status,
    }
