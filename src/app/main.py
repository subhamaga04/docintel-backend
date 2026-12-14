from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware


def create_app(
    settings: Settings | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """App factory: lets tests inject custom Settings and MockTransport cleanly."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = resolved_settings
        transport = http_transport or httpx.AsyncHTTPTransport(local_address="0.0.0.0")
        app.state.http_client = httpx.AsyncClient(
            base_url=str(resolved_settings.gemini_base_url).rstrip("/") + "/",
            transport=transport,
            timeout=httpx.Timeout(
                connect=resolved_settings.http_connect_timeout_s,
                read=resolved_settings.http_read_timeout_s,
                write=10.0,
                pool=5.0,
            ),
            limits=httpx.Limits(
                max_connections=resolved_settings.http_max_connections,
                max_keepalive_connections=resolved_settings.http_max_keepalive_connections,
            ),
            headers={"Content-Type": "application/json"},
        )
        try:
            yield
        finally:
            await app.state.http_client.aclose()

    app = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
