import ssl
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings


def normalize_async_database_url(raw_url: str) -> tuple[str, dict[str, Any]]:
    """Normalizes standard Postgres/Neon URLs for SQLAlchemy + asyncpg."""
    parsed = urlsplit(raw_url.strip())
    scheme = parsed.scheme
    if scheme in ("postgres", "postgresql"):
        scheme = "postgresql+asyncpg"

    query_params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    sslmode = query_params.pop("sslmode", None)
    query_params.pop("channel_binding", None)

    connect_args: dict[str, Any] = {}
    if sslmode and sslmode.lower() != "disable":
        connect_args["ssl"] = ssl.create_default_context()

    if parsed.hostname and "-pooler" in parsed.hostname:
        connect_args["statement_cache_size"] = 0

    normalized_url = urlunsplit(
        (scheme, parsed.netloc, parsed.path, urlencode(query_params), parsed.fragment)
    )
    return normalized_url, connect_args


def create_db_engine(settings: Settings) -> AsyncEngine:
    if settings.database_url is None:
        raise ValueError("DATABASE_URL is not configured.")

    async_url, connect_args = normalize_async_database_url(settings.database_url.get_secret_value())
    return create_async_engine(
        async_url,
        echo=settings.db_echo,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_s,
        pool_pre_ping=True,
        pool_recycle=settings.db_pool_recycle_s,
        connect_args=connect_args,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def check_db_health(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
