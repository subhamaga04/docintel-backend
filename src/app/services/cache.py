import hashlib
import json
import logging
from typing import Any

from redis.asyncio import Redis

logger = logging.getLogger("app.cache")


def build_cache_key(
    *,
    endpoint: str,
    model: str,
    payload: dict[str, Any],
    schema_version: str = "v1",
) -> str:
    """Produces a deterministic SHA-256 cache key from canonicalized request fields."""
    canonical = json.dumps(
        {
            "endpoint": endpoint,
            "model": model,
            "payload": payload,
            "schema_version": schema_version,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"docintel:cache:{schema_version}:{digest}"


class ResponseCache:
    def __init__(
        self,
        redis_client: Redis | None,
        *,
        enabled: bool,
        ttl_seconds: int,
    ) -> None:
        self._redis = redis_client
        self._enabled = enabled
        self._ttl_seconds = ttl_seconds

    @property
    def is_active(self) -> bool:
        return self._enabled and self._redis is not None

    async def get_json(self, key: str) -> dict[str, Any] | None:
        if not self.is_active or self._redis is None:
            return None
        try:
            raw = await self._redis.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning(
                "cache_read_failed",
                extra={"extra_fields": {"error_type": type(exc).__name__}},
            )
            return None

    async def set_json(self, key: str, value: dict[str, Any]) -> None:
        if not self.is_active or self._redis is None:
            return
        try:
            await self._redis.set(key, json.dumps(value), ex=self._ttl_seconds)
        except Exception as exc:
            logger.warning(
                "cache_write_failed",
                extra={"extra_fields": {"error_type": type(exc).__name__}},
            )
