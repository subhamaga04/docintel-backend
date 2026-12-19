from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import Depends, Header, Request, Response
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import DatabaseUnavailableError, RateLimitExceededError
from app.core.security import get_rate_limit_subject, verify_api_key_header
from app.services.cache import ResponseCache
from app.services.embeddings import GeminiEmbeddingClient
from app.services.llm_client import GeminiClient
from app.services.rate_limit import RateLimiter


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_http_client(request: Request) -> httpx.AsyncClient:
    return request.app.state.http_client


def get_redis_client(request: Request) -> Redis | None:
    return getattr(request.app.state, "redis_client", None)


def get_llm_client(
    http_client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> GeminiClient:
    return GeminiClient(http_client=http_client, settings=settings)


def get_embedding_client(
    http_client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> GeminiEmbeddingClient:
    return GeminiEmbeddingClient(
        http_client=http_client,
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.gemini_embedding_model,
        output_dimensionality=settings.embedding_dimensions,
        base_url=str(settings.gemini_base_url),
        max_batch_size=settings.embedding_batch_size,
        max_attempts=settings.llm_retry_max_attempts,
        retry_min_wait_s=settings.llm_retry_min_wait_s,
        retry_max_wait_s=settings.llm_retry_max_wait_s,
    )


def get_response_cache(
    redis_client: Annotated[Redis | None, Depends(get_redis_client)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> ResponseCache:
    return ResponseCache(
        redis_client,
        enabled=settings.cache_enabled,
        ttl_seconds=settings.cache_ttl_seconds,
    )


def verify_api_key(
    settings: Annotated[Settings, Depends(get_app_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> str | None:
    return verify_api_key_header(x_api_key, settings)


async def enforce_rate_limit(
    request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_app_settings)],
    redis_client: Annotated[Redis | None, Depends(get_redis_client)],
    api_key: Annotated[str | None, Depends(verify_api_key)],
) -> None:
    limiter = RateLimiter(
        redis_client,
        enabled=settings.rate_limit_enabled,
        limit=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    subject = get_rate_limit_subject(request, api_key)
    result = await limiter.check(subject=subject, scope=request.url.path)
    if result is None:
        return

    headers = result.to_headers()
    if not result.allowed:
        raise RateLimitExceededError(
            retry_after_seconds=result.reset_seconds,
            headers=headers,
        )

    for header_name, header_value in headers.items():
        response.headers[header_name] = header_value


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        raise DatabaseUnavailableError("Database is not configured for this server.")
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def get_optional_db_session(request: Request) -> AsyncIterator[AsyncSession | None]:
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        yield None
        return
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


LLMClientDep = Annotated[GeminiClient, Depends(get_llm_client)]
EmbeddingClientDep = Annotated[GeminiEmbeddingClient, Depends(get_embedding_client)]
DBSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
OptionalDBSessionDep = Annotated[AsyncSession | None, Depends(get_optional_db_session)]
ResponseCacheDep = Annotated[ResponseCache, Depends(get_response_cache)]
