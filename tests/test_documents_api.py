import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx

from app.api.deps import get_db_session
from app.core.config import Settings
from app.main import create_app
from app.services import documents as doc_service


def _settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        gemini_api_key="test-gemini-api-key-12345",
        database_url=None,
        redis_url=None,
        api_keys="",
    )


async def _dummy_db_session():
    yield SimpleNamespace()


async def test_ingest_document_happy_path_and_deduplication(monkeypatch) -> None:
    stored: dict[str, tuple[SimpleNamespace, int]] = {}

    async def fake_ingest(_session, *, title, content, source, chunk_size, chunk_overlap):
        key = content.strip()
        if key in stored:
            doc, count = stored[key]
            return doc, count, True
        doc = SimpleNamespace(
            id=uuid.uuid4(),
            title=title,
            content_sha256="a" * 64,
            created_at=datetime.now(UTC),
        )
        stored[key] = (doc, 2)
        return doc, 2, False

    monkeypatch.setattr("app.api.v1.documents.ingest_document", fake_ingest)

    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    app.dependency_overrides[get_db_session] = _dummy_db_session

    payload = {
        "title": "Architecture Spec",
        "content": "FastAPI lifespan pools.\n\nPostgreSQL pgvector embeddings.",
    }

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r1 = await client.post("/api/v1/documents", json=payload)
            r2 = await client.post("/api/v1/documents", json=payload)

    assert r1.status_code == 201
    assert r1.json()["deduplicated"] is False
    assert r1.json()["chunk_count"] == 2

    assert r2.status_code == 201
    assert r2.json()["deduplicated"] is True
    assert r2.json()["document_id"] == r1.json()["document_id"]


async def test_upload_document_markdown_and_reject_bad_extension(monkeypatch) -> None:
    async def fake_ingest(_session, *, title, content, source, chunk_size, chunk_overlap):
        doc = SimpleNamespace(
            id=uuid.uuid4(),
            title=title,
            content_sha256="b" * 64,
            created_at=datetime.now(UTC),
        )
        return doc, 1, False

    monkeypatch.setattr("app.api.v1.documents.ingest_document", fake_ingest)

    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    app.dependency_overrides[get_db_session] = _dummy_db_session

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            ok = await client.post(
                "/api/v1/documents/upload",
                files={"file": ("notes.md", b"# Heading\n\nValid markdown body.", "text/markdown")},
            )
            bad = await client.post(
                "/api/v1/documents/upload",
                files={"file": ("payload.exe", b"binary", "application/octet-stream")},
            )

    assert ok.status_code == 201
    assert ok.json()["title"] == "notes.md"
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "INVALID_DOCUMENT"


async def test_get_and_delete_document_not_found_and_success(monkeypatch) -> None:
    missing_id = uuid.uuid4()
    existing_id = uuid.uuid4()

    async def fake_get(_session, doc_id):
        if doc_id == missing_id:
            raise doc_service.DocumentNotFoundError("Not found")
        doc = SimpleNamespace(
            id=existing_id,
            title="Found Doc",
            content_sha256="c" * 64,
            created_at=datetime.now(UTC),
        )
        chunks = [
            SimpleNamespace(chunk_index=0, content="Chunk 0", metadata_json={"token_count": 2})
        ]
        return doc, chunks

    async def fake_delete(_session, doc_id):
        if doc_id == missing_id:
            raise doc_service.DocumentNotFoundError("Not found")

    monkeypatch.setattr("app.api.v1.documents.get_document_with_chunks", fake_get)
    monkeypatch.setattr("app.api.v1.documents.delete_document", fake_delete)

    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    app.dependency_overrides[get_db_session] = _dummy_db_session

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_404 = await client.get(f"/api/v1/documents/{missing_id}")
            r_200 = await client.get(f"/api/v1/documents/{existing_id}")
            r_del = await client.delete(f"/api/v1/documents/{existing_id}")

    assert r_404.status_code == 404
    assert r_404.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"
    assert r_200.status_code == 200
    assert r_200.json()["chunks"][0]["token_count"] == 2
    assert r_del.status_code == 204


async def test_documents_returns_503_when_db_unconfigured() -> None:
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.get("/api/v1/documents")

    assert res.status_code == 503
    assert res.json()["error"]["code"] == "DATABASE_UNAVAILABLE"
