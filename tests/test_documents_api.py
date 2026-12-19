import json
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx

from app.api.deps import get_db_session
from app.core.config import Settings
from app.main import create_app
from app.services import documents as doc_service
from app.services.embeddings import GeminiEmbeddingClient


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
    stored: dict[str, tuple[SimpleNamespace, int, int]] = {}

    async def fake_ingest(
        _session,
        *,
        title,
        content,
        source,
        chunk_size,
        chunk_overlap,
        embedding_client=None,
    ):
        assert embedding_client is not None
        key = content.strip()
        if key in stored:
            doc, count, embedded = stored[key]
            return doc, count, embedded, True
        doc = SimpleNamespace(
            id=uuid.uuid4(),
            title=title,
            content_sha256="a" * 64,
            created_at=datetime.now(UTC),
        )
        stored[key] = (doc, 2, 2)
        return doc, 2, 2, False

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
    assert r1.json()["embedded_chunk_count"] == 2

    assert r2.status_code == 201
    assert r2.json()["deduplicated"] is True
    assert r2.json()["document_id"] == r1.json()["document_id"]


async def test_upload_document_markdown_and_reject_bad_extension(monkeypatch) -> None:
    async def fake_ingest(
        _session,
        *,
        title,
        content,
        source,
        chunk_size,
        chunk_overlap,
        embedding_client=None,
    ):
        doc = SimpleNamespace(
            id=uuid.uuid4(),
            title=title,
            content_sha256="b" * 64,
            created_at=datetime.now(UTC),
        )
        return doc, 1, 1, False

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
    assert ok.json()["embedded_chunk_count"] == 1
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
            SimpleNamespace(
                chunk_index=0,
                content="Chunk 0",
                metadata_json={"token_count": 2},
                embedding=[0.1, 0.2],
            )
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
    assert r_200.json()["chunks"][0]["has_embedding"] is True
    assert r_del.status_code == 204


async def test_backfill_document_embeddings_endpoint(monkeypatch) -> None:
    missing_id = uuid.uuid4()
    existing_id = uuid.uuid4()

    async def fake_embed(_session, doc_id, _embedder):
        if doc_id == missing_id:
            raise doc_service.DocumentNotFoundError("Not found")
        doc = SimpleNamespace(id=existing_id, title="Backfill Doc")
        return doc, 3, 2, 3

    monkeypatch.setattr("app.api.v1.documents.embed_document_chunks", fake_embed)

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
            r_404 = await client.post(f"/api/v1/documents/{missing_id}/embed")
            r_200 = await client.post(f"/api/v1/documents/{existing_id}/embed")

    assert r_404.status_code == 404
    assert r_200.status_code == 200
    body = r_200.json()
    assert body["embedding_model"] == "gemini-embedding-001"
    assert body["dimensions"] == 768
    assert body["newly_embedded"] == 2
    assert body["total_embedded"] == 3


async def test_ingest_document_service_embeds_chunks_and_skips_on_dedup() -> None:
    embed_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal embed_calls
        embed_calls += 1
        assert request.url.path == "/v1beta/models/gemini-embedding-001:batchEmbedContents"
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"embeddings": [{"values": [3.0, 4.0, 0.0, 0.0]} for _ in body["requests"]]},
        )

    class FakeResult:
        def __init__(self, *, scalar=None, row=None) -> None:
            self._scalar = scalar
            self._row = row

        def scalar_one_or_none(self):
            return self._scalar

        def one(self):
            return self._row

    class FakeSession:
        def __init__(self) -> None:
            self.doc = None
            self.chunks = []
            self.rollbacks = 0

        async def execute(self, stmt):
            sql = str(stmt)
            if "count(" in sql.lower():
                return FakeResult(
                    row=(len(self.chunks), sum(1 for c in self.chunks if c.embedding is not None))
                )
            return FakeResult(scalar=self.doc)

        def add(self, obj) -> None:
            self.doc = obj

        def add_all(self, objs) -> None:
            self.chunks.extend(objs)

        async def flush(self) -> None:
            assert self.doc is not None
            self.doc.id = uuid.uuid4()
            self.doc.created_at = datetime.now(UTC)

        async def commit(self) -> None:
            return None

        async def refresh(self, _obj) -> None:
            return None

        async def rollback(self) -> None:
            self.rollbacks += 1

    session = FakeSession()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        embedder = GeminiEmbeddingClient(
            http_client=http_client,
            api_key="test-key",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            output_dimensionality=4,
            retry_min_wait_s=0.0,
            retry_max_wait_s=0.0,
        )

        doc1, total1, embedded1, dedup1 = await doc_service.ingest_document(
            session,  # type: ignore[arg-type]
            title="Spec",
            content="Paragraph one.\n\nParagraph two.",
            chunk_size=100,
            chunk_overlap=10,
            embedding_client=embedder,
        )
        doc2, total2, embedded2, dedup2 = await doc_service.ingest_document(
            session,  # type: ignore[arg-type]
            title="Spec",
            content="Paragraph one.\n\nParagraph two.",
            chunk_size=100,
            chunk_overlap=10,
            embedding_client=embedder,
        )

    assert embed_calls == 1
    assert dedup1 is False
    assert total1 == 1 and embedded1 == 1
    assert session.rollbacks == 1
    assert session.chunks[0].embedding == [0.6, 0.8, 0.0, 0.0]

    assert dedup2 is True
    assert doc2.id == doc1.id
    assert total2 == 1 and embedded2 == 1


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
