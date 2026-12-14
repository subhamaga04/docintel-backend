import json

import httpx


async def test_generate_recovers_from_transient_503(make_client) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(status_code=503, text="Temporary upstream overload")
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Recovered cleanly."}]}}],
                "usageMetadata": {
                    "promptTokenCount": 6,
                    "candidatesTokenCount": 3,
                    "totalTokenCount": 9,
                },
            },
        )

    async with make_client(handler) as client:
        res = await client.post("/api/v1/generate", json={"prompt": "Ping"})

    assert res.status_code == 200
    assert calls == 3
    assert res.json()["text"] == "Recovered cleanly."


async def test_generate_does_not_retry_permanent_400(make_client) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code=400, text="Invalid argument in payload")

    async with make_client(handler) as client:
        res = await client.post("/api/v1/generate", json={"prompt": "Bad payload"})

    assert res.status_code == 502
    assert calls == 1
    assert res.json()["error"]["code"] == "UPSTREAM_LLM_ERROR"


async def test_generate_exhausts_retries_on_429(make_client) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code=429, text="Rate limit exceeded")

    async with make_client(handler) as client:
        res = await client.post("/api/v1/generate", json={"prompt": "Burst traffic"})

    assert res.status_code == 429
    assert calls == 3
    assert res.json()["error"]["code"] == "UPSTREAM_RATE_LIMITED"


async def test_extract_happy_path_forwards_schema_and_counts_attempts(make_client) -> None:
    calls = 0
    captured_config: dict = {}

    valid_extraction = {
        "reasoning": "Priya rolled back v2.8 after a Redis spike; Rohan owns pool limits.",
        "summary": "Checkout API recovered after rollback and pool limit follow-up was assigned.",
        "sentiment": "neutral",
        "key_entities": [{"name": "Redis", "entity_type": "technology"}],
        "action_items": [
            {"task": "Add connection pool limits", "owner": "Rohan", "priority": "high"}
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls, captured_config
        calls += 1
        body = json.loads(request.content.decode())
        captured_config = body["generationConfig"]
        if calls == 1:
            return httpx.Response(status_code=503, text="Transient spike")
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [{"content": {"parts": [{"text": json.dumps(valid_extraction)}]}}],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 80,
                    "totalTokenCount": 130,
                },
            },
        )

    async with make_client(handler) as client:
        res = await client.post(
            "/api/v1/extract",
            json={
                "text": "Priya rolled back v2.8 after a Redis spike. Rohan will add pool limits.",
                "focus": "engineering follow-ups",
            },
        )

    assert res.status_code == 200
    assert calls == 2
    assert captured_config["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in captured_config
    assert list(captured_config["responseJsonSchema"]["properties"].keys())[0] == "reasoning"

    data = res.json()
    assert data["attempts"] == 2
    assert data["extraction"]["sentiment"] == "neutral"
    assert data["extraction"]["action_items"][0]["owner"] == "Rohan"
    assert data["usage"]["total_tokens"] == 130


async def test_extract_invalid_llm_json_returns_structured_output_error(make_client) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        broken_payload = json.dumps(
            {
                "reasoning": "Some text",
                "summary": "   ",  # violates non-blank validator
                "sentiment": "angry",  # invalid Literal enum
            }
        )
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [{"content": {"parts": [{"text": broken_payload}]}}],
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 15,
                    "totalTokenCount": 35,
                },
            },
        )

    async with make_client(handler) as client:
        res = await client.post(
            "/api/v1/extract",
            json={"text": "This input text is definitely longer than ten characters."},
        )

    assert res.status_code == 502
    assert calls == 1
    assert res.json()["error"]["code"] == "STRUCTURED_OUTPUT_ERROR"


async def test_extract_rejects_whitespace_only_input(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Whitespace-only input must fail validation before upstream call")

    async with make_client(handler) as client:
        res = await client.post(
            "/api/v1/extract",
            json={"text": "               "},
        )

    assert res.status_code == 422
    assert res.json()["error"]["code"] == "VALIDATION_ERROR"
