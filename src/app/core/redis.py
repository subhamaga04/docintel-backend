from redis.asyncio import Redis

from app.core.config import Settings


def create_redis_client(
    settings: Settings,
    *,
    socket_timeout: float | None = None,
) -> Redis:
    if settings.redis_url is None:
        raise ValueError("REDIS_URL is not configured.")

    resolved_timeout = settings.redis_socket_timeout_s if socket_timeout is None else socket_timeout
    return Redis.from_url(
        settings.redis_url.get_secret_value().strip(),
        encoding="utf-8",
        decode_responses=True,
        socket_connect_timeout=settings.redis_socket_timeout_s,
        socket_timeout=resolved_timeout,
        health_check_interval=30,
    )


async def check_redis_health(client: Redis) -> None:
    await client.ping()
