from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.main import create_app


def make_test_settings() -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        log_level="WARNING",
        gemini_api_key=SecretStr("test-fake-api-key-12345"),
        gemini_model="gemini-3.5-flash-lite",
        gemini_base_url="https://generativelanguage.googleapis.com/v1beta",
        llm_retry_max_attempts=3,
        llm_retry_min_wait_s=0.0,
        llm_retry_max_wait_s=0.0,
        llm_retry_jitter_s=0.0,
        redis_url=None,
        api_keys="",
    )


@pytest.fixture
def make_client() -> Callable[
    [Callable[[httpx.Request], httpx.Response]],
    AsyncIterator[httpx.AsyncClient],
]:
    """Factory that mounts a MockTransport into the real FastAPI lifespan."""

    @asynccontextmanager
    async def _client(
        handler: Callable[[httpx.Request], httpx.Response],
    ) -> AsyncIterator[httpx.AsyncClient]:
        app = create_app(
            settings=make_test_settings(),
            http_transport=httpx.MockTransport(handler),
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                yield client

    return _client
