import json

import httpx


async def test_health_and_readiness(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Health checks must never make upstream HTTP calls")

    async with make_client(handler) as client:
        health = await client.get("/api/v1/healthz")
        ready = await client.get("/api/v1/readyz")

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert "x-request-id" in health.headers

    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["model"] == "gemini-3.5-flash-lite"


async def test_generate_happy_path_and_header_auth(make_client) -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("x-goog-api-key", "")
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "B+ trees keep values in leaves."}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 18,
                },
            },
        )

    async with make_client(handler) as client:
        res = await client.post(
            "/api/v1/generate",
            json={"prompt": "Explain B+ trees", "max_tokens": 64},
            headers={"X-Request-ID": "req-test-123"},
        )

    assert res.status_code == 200
    assert res.headers["x-request-id"] == "req-test-123"
    # Verify API key is in header and NEVER leaked in the URL query string
    assert captured["api_key"] == "test-fake-api-key-12345"
    assert "key=" not in captured["url"]

    body = res.json()
    assert body["request_id"] == "req-test-123"
    assert body["text"] == "B+ trees keep values in leaves."
    assert body["usage"]["total_tokens"] == 18
    assert body["usage"]["estimated_cost_usd"] > 0
    assert body["timing"]["latency_ms"] >= 0


async def test_generate_validation_error_extra_forbid(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Validation must reject bad input before calling upstream")

    async with make_client(handler) as client:
        res = await client.post(
            "/api/v1/generate",
            json={"prompt": "Hello", "temprature": 0.9},
        )

    assert res.status_code == 422
    err = res.json()["error"]
    assert err["code"] == "VALIDATION_ERROR"
    assert err["request_id"] == res.headers["x-request-id"]
    assert any("temprature" in item["field"] for item in err["details"])


async def test_generate_upstream_timeout(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated Gemini read timeout")

    async with make_client(handler) as client:
        res = await client.post("/api/v1/generate", json={"prompt": "Hello"})

    assert res.status_code == 504
    err = res.json()["error"]
    assert err["code"] == "UPSTREAM_TIMEOUT"
    assert err["request_id"] == res.headers["x-request-id"]


async def test_generate_stream_sse_ordering_and_ttft(make_client) -> None:
    chunk_1 = json.dumps(
        {
            "candidates": [{"content": {"parts": [{"text": "Hello "}]}}],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 1,
                "totalTokenCount": 6,
            },
        }
    )
    chunk_2 = json.dumps(
        {
            "candidates": [{"content": {"parts": [{"text": "world!"}]}}],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 3,
                "totalTokenCount": 8,
            },
        }
    )
    sse_payload = f"data: {chunk_1}\n\ndata: {chunk_2}\n\n".encode()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("alt") == "sse"
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload,
        )

    async with make_client(handler) as client:
        res = await client.post(
            "/api/v1/generate/stream",
            json={"prompt": "Say hello"},
        )

    assert res.status_code == 200
    assert res.headers["x-accel-buffering"] == "no"
    assert res.headers["cache-control"] == "no-cache"

    frames = [block for block in res.text.strip().split("\n\n") if block]
    assert len(frames) == 3

    parsed = []
    for frame in frames:
        lines = frame.splitlines()
        event_name = lines[0].removeprefix("event: ")
        event_data = json.loads(lines[1].removeprefix("data: "))
        parsed.append((event_name, event_data))

    assert parsed[0] == ("token", {"type": "token", "delta": "Hello "})
    assert parsed[1] == ("token", {"type": "token", "delta": "world!"})
    assert parsed[2][0] == "done"
    assert parsed[2][1]["usage"]["total_tokens"] == 8
    assert parsed[2][1]["timing"]["ttft_ms"] is not None


async def test_generate_stream_upstream_error_emits_error_frame(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=503, text="Service temporarily overloaded")

    async with make_client(handler) as client:
        res = await client.post(
            "/api/v1/generate/stream",
            json={"prompt": "Trigger failure"},
        )

    assert res.status_code == 200
    assert "event: error" in res.text
    assert "UPSTREAM_LLM_ERROR" in res.text
