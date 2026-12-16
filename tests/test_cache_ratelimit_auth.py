import json

import httpx

from app.core.config import Settings
from app.main import create_app
from app.services.cache import build_cache_key


class _FakeRedis:
    def __init__(self, *, fail_all: bool = False) -> None:
        self._fail_all = fail_all
        self.store: dict[str, tuple[str, int | None]] = {}
        self.counters: dict[str, int] = {}

    async def ping(self) -> bool:
        if self._fail_all:
            raise ConnectionError("Simulated Redis outage")
        return True

    async def get(self, key: str) -> str | None:
        if self._fail_all:
            raise ConnectionError("Simulated Redis read failure")
        entry = self.store.get(key)
        return entry[0] if entry is not None else None

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        if self._fail_all:
            raise ConnectionError("Simulated Redis write failure")
        self.store[key] = (value, ex)
        return True

    async def eval(
        self,
        _script: str,
        _numkeys: int,
        key: str,
        window_ms: int,
    ) -> list[int]:
        if self._fail_all:
            raise ConnectionError("Simulated Redis Lua failure")
        current = self.counters.get(key, 0) + 1
        self.counters[key] = current
        return [current, int(window_ms)]


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "_env_file": None,
        "gemini_api_key": "test-gemini-api-key-12345",
        "database_url": None,
        "redis_url": None,
        "api_keys": "",
        "cache_enabled": True,
        "cache_ttl_seconds": 300,
        "rate_limit_enabled": True,
        "rate_limit_requests": 30,
        "rate_limit_window_seconds": 60,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def _mock_generate_response(text: str = "Mocked answer") -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "candidates": [{"content": {"parts": [{"text": text}]}}],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15,
            },
        },
    )


def _mock_extract_response() -> httpx.Response:
    extracted = json.dumps(
        {
            "reasoning": "Redis cache reduced latency.",
            "summary": "Redis cache active.",
            "sentiment": "positive",
            "key_entities": [{"name": "Redis", "entity_type": "technology"}],
            "action_items": [],
        }
    )
    return httpx.Response(
        status_code=200,
        json={
            "candidates": [{"content": {"parts": [{"text": extracted}]}}],
            "usageMetadata": {
                "promptTokenCount": 40,
                "candidatesTokenCount": 30,
                "totalTokenCount": 70,
            },
        },
    )


def test_build_cache_key_is_order_independent_and_model_scoped() -> None:
    k1 = build_cache_key(
        endpoint="/api/v1/extract",
        model="gemini-3.5-flash-lite",
        payload={"text": "hello", "focus": "tasks"},
    )
    k2 = build_cache_key(
        endpoint="/api/v1/extract",
        model="gemini-3.5-flash-lite",
        payload={"focus": "tasks", "text": "hello"},
    )
    k3 = build_cache_key(
        endpoint="/api/v1/extract",
        model="gemini-2.5-pro",
        payload={"text": "hello", "focus": "tasks"},
    )
    assert k1 == k2
    assert k1 != k3


async def test_extract_cache_miss_then_hit_calls_upstream_once() -> None:
    upstream_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return _mock_extract_response()

    fake_redis = _FakeRedis()
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(handler),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )
    body = {"text": "Redis caching avoids redundant Gemini calls on identical payloads."}

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            first = await client.post("/api/v1/extract", json=body)
            second = await client.post("/api/v1/extract", json=body)

    assert first.status_code == 200
    assert first.headers["x-cache"] == "MISS"
    assert first.json()["usage"]["total_tokens"] == 70

    assert second.status_code == 200
    assert second.headers["x-cache"] == "HIT"
    assert second.json()["usage"]["total_tokens"] == 0
    assert second.json()["usage"]["estimated_cost_usd"] == 0.0
    assert second.json()["extraction"] == first.json()["extraction"]
    assert second.json()["request_id"] != first.json()["request_id"]
    assert upstream_calls == 1


async def test_generate_nonzero_temperature_bypasses_cache() -> None:
    upstream_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return _mock_generate_response(f"Answer #{upstream_calls}")

    fake_redis = _FakeRedis()
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(handler),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )
    body = {"prompt": "Give me a creative tagline", "temperature": 0.7}

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r1 = await client.post("/api/v1/generate", json=body)
            r2 = await client.post("/api/v1/generate", json=body)

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.headers["x-cache"] == "BYPASS"
    assert r2.headers["x-cache"] == "BYPASS"
    assert upstream_calls == 2


async def test_rate_limiter_enforces_limit_with_429_and_headers() -> None:
    upstream_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return _mock_generate_response()

    fake_redis = _FakeRedis()
    app = create_app(
        settings=_settings(rate_limit_requests=2, rate_limit_window_seconds=60),
        http_transport=httpx.MockTransport(handler),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r1 = await client.post("/api/v1/generate", json={"prompt": "One"})
            r2 = await client.post("/api/v1/generate", json={"prompt": "Two"})
            r3 = await client.post("/api/v1/generate", json={"prompt": "Three"})

    assert r1.status_code == 200
    assert r1.headers["x-ratelimit-limit"] == "2"
    assert r1.headers["x-ratelimit-remaining"] == "1"

    assert r2.status_code == 200
    assert r2.headers["x-ratelimit-remaining"] == "0"

    assert r3.status_code == 429
    assert r3.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert r3.headers["retry-after"] == "60"
    assert r3.headers["x-ratelimit-remaining"] == "0"
    assert upstream_calls == 2


async def test_api_key_auth_rejects_missing_or_invalid_and_allows_valid() -> None:
    upstream_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return _mock_generate_response()

    app = create_app(
        settings=_settings(api_keys="alpha-key-111,beta-key-222"),
        http_transport=httpx.MockTransport(handler),
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            missing = await client.post("/api/v1/generate", json={"prompt": "Hi"})
            wrong = await client.post(
                "/api/v1/generate",
                json={"prompt": "Hi"},
                headers={"X-API-Key": "wrong-key"},
            )
            valid = await client.post(
                "/api/v1/generate",
                json={"prompt": "Hi"},
                headers={"X-API-Key": "beta-key-222"},
            )

    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "UNAUTHORIZED"
    assert wrong.status_code == 401
    assert wrong.json()["error"]["code"] == "UNAUTHORIZED"
    assert valid.status_code == 200
    assert upstream_calls == 1


async def test_rate_limit_buckets_are_isolated_per_api_key() -> None:
    app = create_app(
        settings=_settings(
            api_keys="client-a-key,client-b-key",
            rate_limit_requests=1,
            rate_limit_window_seconds=60,
        ),
        http_transport=httpx.MockTransport(lambda _req: _mock_generate_response()),
        redis_client=_FakeRedis(),  # type: ignore[arg-type]
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            a1 = await client.post(
                "/api/v1/generate",
                json={"prompt": "A1"},
                headers={"X-API-Key": "client-a-key"},
            )
            a2 = await client.post(
                "/api/v1/generate",
                json={"prompt": "A2"},
                headers={"X-API-Key": "client-a-key"},
            )
            b1 = await client.post(
                "/api/v1/generate",
                json={"prompt": "B1"},
                headers={"X-API-Key": "client-b-key"},
            )

    assert a1.status_code == 200
    assert a2.status_code == 429
    assert b1.status_code == 200


async def test_redis_outage_fails_open_on_cache_and_rate_limit() -> None:
    upstream_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return _mock_extract_response()

    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(handler),
        redis_client=_FakeRedis(fail_all=True),  # type: ignore[arg-type]
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/extract",
                json={"text": "Redis is down right now but extraction must stay up."},
            )

    assert res.status_code == 200
    assert upstream_calls == 1


async def test_readyz_reports_redis_ok_and_degraded() -> None:
    app_ok = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
        redis_client=_FakeRedis(fail_all=False),  # type: ignore[arg-type]
    )
    app_degraded = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
        redis_client=_FakeRedis(fail_all=True),  # type: ignore[arg-type]
    )

    async with app_ok.router.lifespan_context(app_ok):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_ok),
            base_url="http://testserver",
        ) as client:
            res_ok = await client.get("/api/v1/readyz")

    async with app_degraded.router.lifespan_context(app_degraded):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_degraded),
            base_url="http://testserver",
        ) as client:
            res_degraded = await client.get("/api/v1/readyz")

    assert res_ok.status_code == 200
    assert res_ok.json()["redis"] == "ok"

    assert res_degraded.status_code == 200
    assert res_degraded.json()["status"] == "ready"
    assert res_degraded.json()["redis"] == "degraded"
