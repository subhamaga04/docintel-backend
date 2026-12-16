import logging
import math
from dataclasses import dataclass

from redis.asyncio import Redis

logger = logging.getLogger("app.rate_limit")

FIXED_WINDOW_LUA = """
local current = redis.call("INCR", KEYS[1])
if current == 1 then
    redis.call("PEXPIRE", KEYS[1], ARGV[1])
end
local ttl = redis.call("PTTL", KEYS[1])
if ttl < 0 then
    redis.call("PEXPIRE", KEYS[1], ARGV[1])
    ttl = tonumber(ARGV[1])
end
return {current, ttl}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int

    def to_headers(self) -> dict[str, str]:
        return {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(self.remaining),
            "X-RateLimit-Reset": str(self.reset_seconds),
        }


class RateLimiter:
    def __init__(
        self,
        redis_client: Redis | None,
        *,
        enabled: bool,
        limit: int,
        window_seconds: int,
    ) -> None:
        self._redis = redis_client
        self._enabled = enabled
        self._limit = limit
        self._window_seconds = window_seconds

    async def check(self, subject: str, scope: str) -> RateLimitResult | None:
        if not self._enabled or self._redis is None:
            return None

        key = f"docintel:rl:{scope}:{subject}"
        window_ms = self._window_seconds * 1000
        try:
            current_raw, ttl_raw = await self._redis.eval(FIXED_WINDOW_LUA, 1, key, window_ms)
            current = int(current_raw)
            ttl_ms = int(ttl_raw)
        except Exception as exc:
            logger.warning(
                "rate_limit_check_failed",
                extra={"extra_fields": {"error_type": type(exc).__name__}},
            )
            return None

        reset_seconds = max(1, math.ceil(ttl_ms / 1000))
        remaining = max(0, self._limit - current)
        return RateLimitResult(
            allowed=current <= self._limit,
            limit=self._limit,
            remaining=remaining,
            reset_seconds=reset_seconds,
        )
