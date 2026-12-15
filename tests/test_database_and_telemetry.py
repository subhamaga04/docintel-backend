from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx

from app.api.deps import get_db_session
from app.core.config import Settings
from app.core.database import normalize_async_database_url
from app.main import create_app
from app.models.request_log import RequestLog
from app.services.telemetry import record_request_log


class _FakeConn:
    def __init__(self, should_fail: bool = False) -> None:
        self._should_fail = should_fail
        self.queries: list[str] = []

    async def execute(self, statement: object) -> None:
        self.queries.append(str(statement))
        if self._should_fail:
            raise ConnectionError("Simulated Neon outage")


class _FakeEngine:
    def __init__(self, should_fail: bool = False) -> None:
        self.conn = _FakeConn(should_fail=should_fail)

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[_FakeConn]:
        yield self.conn


class _FakeExecuteResult:
    def __init__(self, rows: list[SimpleNamespace]) -> None:
        self._rows = rows

    def all(self) -> list[SimpleNamespace]:
        return self._rows


class _FakeSession:
    def __init__(
        self,
        *,
        rows: list[SimpleNamespace] | None = None,
        fail_on_commit: bool = False,
    ) -> None:
        self._rows = rows or []
        self._fail_on_commit = fail_on_commit
        self.added: list[object] = []
        self.committed = False
        self.rolled_back = False

    def add(self, obj: object) -> None:
        self.added.append(obj)

    async def commit(self) -> None:
        if self._fail_on_commit:
            raise RuntimeError("Simulated DB write failure")
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True

    async def execute(self, _stmt: object) -> _FakeExecuteResult:
        return _FakeExecuteResult(self._rows)


def _offline_settings() -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-gemini-api-key-12345",
        database_url=None,
    )


def test_normalize_async_database_url_handles_neon_ssl_and_pooler() -> None:
    raw = (
        "postgresql://user:pass@ep-cool-123-pooler.ap-southeast-1.aws.neon.tech/"
        "neondb?sslmode=require&channel_binding=require"
    )
    normalized, connect_args = normalize_async_database_url(raw)

    assert normalized.startswith("postgresql+asyncpg://")
    assert "sslmode" not in normalized
    assert "channel_binding" not in normalized
    assert "ssl" in connect_args
    assert connect_args["statement_cache_size"] == 0


async def test_readyz_executes_select_1_and_returns_ok() -> None:
    app = create_app(
        settings=_offline_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    fake_engine = _FakeEngine(should_fail=False)

    async with app.router.lifespan_context(app):
        app.state.db_engine = fake_engine
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.get("/api/v1/readyz")

    assert res.status_code == 200
    assert res.json()["database"] == "ok"
    assert fake_engine.conn.queries == ["SELECT 1"]


async def test_readyz_returns_503_when_db_check_fails() -> None:
    app = create_app(
        settings=_offline_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    fake_engine = _FakeEngine(should_fail=True)

    async with app.router.lifespan_context(app):
        app.state.db_engine = fake_engine
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.get("/api/v1/readyz")

    assert res.status_code == 503
    assert res.json()["error"]["code"] == "DATABASE_UNAVAILABLE"


async def test_telemetry_summary_returns_503_when_db_unconfigured(make_client) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Telemetry summary must not call upstream LLM")

    async with make_client(handler) as client:
        res = await client.get("/api/v1/telemetry/summary")

    assert res.status_code == 503
    assert res.json()["error"]["code"] == "DATABASE_UNAVAILABLE"


async def test_telemetry_summary_computes_weighted_latency_and_totals() -> None:
    app = create_app(
        settings=_offline_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    fake_rows = [
        SimpleNamespace(
            endpoint="/api/v1/extract",
            request_count=2,
            total_tokens=300,
            total_cost_usd=0.0002,
            avg_latency_ms=100.0,
        ),
        SimpleNamespace(
            endpoint="/api/v1/generate",
            request_count=1,
            total_tokens=150,
            total_cost_usd=0.0001,
            avg_latency_ms=400.0,
        ),
    ]
    fake_session = _FakeSession(rows=fake_rows)

    async def _override_db() -> AsyncIterator[_FakeSession]:
        yield fake_session

    app.dependency_overrides[get_db_session] = _override_db

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.get("/api/v1/telemetry/summary")

    assert res.status_code == 200
    body = res.json()
    assert body["total_requests"] == 3
    assert body["total_tokens"] == 450
    assert body["total_cost_usd"] == 0.0003
    # Weighted average: (2 * 100.0 + 1 * 400.0) / 3 = 200.0
    assert body["avg_latency_ms"] == 200.0
    assert len(body["by_endpoint"]) == 2


async def test_record_request_log_fails_open_and_rolls_back_on_db_error() -> None:
    failing_session = _FakeSession(fail_on_commit=True)

    await record_request_log(
        failing_session,  # type: ignore[arg-type]
        request_id="req-123",
        endpoint="/api/v1/extract",
        model="gemini-3.5-flash-lite",
        status_code=200,
        attempts=1,
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        estimated_cost_usd=0.00001,
        latency_ms=123.45,
    )

    assert len(failing_session.added) == 1
    assert isinstance(failing_session.added[0], RequestLog)
    assert failing_session.committed is False
    assert failing_session.rolled_back is True
