from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", status_code=status.HTTP_200_OK)
async def liveness() -> dict[str, str]:
    """Liveness probe: confirms the event loop is responsive. Zero external I/O."""
    return {"status": "ok"}


@router.get("/readyz")
async def readiness(request: Request) -> JSONResponse:
    """Readiness probe: confirms shared resources (HTTP pool, config) are live."""
    http_client = getattr(request.app.state, "http_client", None)
    if http_client is None or http_client.is_closed:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "reason": "http_client_unavailable"},
        )

    settings = request.app.state.settings
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ready",
            "env": settings.app_env,
            "model": settings.gemini_model,
        },
    )
