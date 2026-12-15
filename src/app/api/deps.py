from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import DatabaseUnavailableError
from app.services.llm_client import GeminiClient


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_http_client(request: Request) -> httpx.AsyncClient:
    return request.app.state.http_client


def get_llm_client(
    http_client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> GeminiClient:
    return GeminiClient(http_client=http_client, settings=settings)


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
DBSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
OptionalDBSessionDep = Annotated[AsyncSession | None, Depends(get_optional_db_session)]
