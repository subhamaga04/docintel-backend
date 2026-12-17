import httpx

from app.core.config import Settings
from app.main import create_app


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "_env_file": None,
        "gemini_api_key": "test-gemini-api-key-12345",
        "database_url": None,
        "redis_url": None,
        "api_keys": "",
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


async def test_openapi_exposes_all_v1_endpoints() -> None:
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.get("/openapi.json")

    assert res.status_code == 200
    paths = set(res.json()["paths"].keys())
    expected = {
        "/api/v1/healthz",
        "/api/v1/readyz",
        "/api/v1/generate",
        "/api/v1/generate/stream",
        "/api/v1/extract",
        "/api/v1/telemetry/summary",
    }
    assert expected.issubset(paths)


async def test_healthz_bypasses_api_key_auth_for_container_probes() -> None:
    app = create_app(
        settings=_settings(api_keys="secret-prod-key-999"),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.get("/api/v1/healthz")

    assert res.status_code == 200
    assert res.json() == {"status": "ok"}
    assert res.headers.get("x-request-id")


async def test_readyz_reports_unconfigured_optional_backends_cleanly() -> None:
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.get("/api/v1/readyz")

    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ready"
    assert body["database"] == "unconfigured"
    assert body["redis"] == "unconfigured"
