from typing import Annotated

import httpx
from fastapi import Depends, Request

from app.core.config import Settings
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


LLMClientDep = Annotated[GeminiClient, Depends(get_llm_client)]
