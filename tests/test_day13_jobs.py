import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.config import Settings
from app.main import create_app
from app.services.jobs import (
    INGESTION_PROCESSING_KEY,
    INGESTION_QUEUE_KEY,
    JOB_PAYLOAD_PREFIX,
    pop_next_job_id,
    process_ingestion_job,
    requeue_inflight_jobs,
)


def _settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        gemini_api_key="test-gemini-api-key-12345",
        database_url=None,
        redis_url=None,
        api_keys="",
        embed_on_ingest=False,
    )


class _FakePipeline:
    def __init__(self, redis: "_FakeRedis") -> None:
        self._redis = redis
        self._ops: list[tuple[str, tuple]] = []

    def set(self, key: str, value: str, ex: int | None = None) -> "_FakePipeline":
        self._ops.append(("set", (key, value, ex)))
        return self

    def lpush(self, key: str, value: str) -> "_FakePipeline":
        self._ops.append(("lpush", (key, value)))
        return self

    async def execute(self) -> list:
        if self._redis.fail_all:
            raise RedisConnectionError("simulated redis outage")
        results = []
        for op, args in self._ops:
            if op == "set":
                key, value, _ex = args
                self._redis.kv[key] = value
                results.append(True)
            elif op == "lpush":
                key, value = args
                self._redis.lists.setdefault(key, deque()).appendleft(value)
                results.append(len(self._redis.lists[key]))
        return results


class _FakeRedis:
    def __init__(self, *, fail_all: bool = False) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, deque[str]] = {}
        self.fail_all = fail_all

    def pipeline(self, transaction: bool = True) -> _FakePipeline:
        assert transaction is True
        return _FakePipeline(self)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        if self.fail_all:
            raise RedisConnectionError("simulated redis outage")
        self.kv[key] = value
        return True

    async def get(self, key: str) -> str | None:
        if self.fail_all:
            raise RedisConnectionError("simulated redis outage")
        return self.kv.get(key)

    async def delete(self, key: str) -> int:
        return 1 if self.kv.pop(key, None) is not None else 0

    async def llen(self, key: str) -> int:
        if self.fail_all:
            raise RedisConnectionError("simulated redis outage")
        return len(self.lists.get(key, deque()))

    async def lmove(self, src: str, dest: str, src_side: str, dest_side: str) -> str | None:
        q = self.lists.get(src)
        if not q:
            return None
        val = q.pop() if src_side == "RIGHT" else q.popleft()
        target = self.lists.setdefault(dest, deque())
        if dest_side == "LEFT":
            target.appendleft(val)
        else:
            target.append(val)
        return val

    async def blmove(self, first_list: str, second_list: str, *_args, **kwargs) -> str | None:
        actual_src = kwargs.get("src", "RIGHT")
        actual_dest = kwargs.get("dest", "LEFT")
        return await self.lmove(first_list, second_list, actual_src, actual_dest)

    async def lrem(self, key: str, count: int, value: str) -> int:
        q = self.lists.get(key)
        if not q:
            return 0
        removed = 0
        items = list(q)
        new_items: list[str] = []
        for item in items:
            if item == value and (count == 0 or removed < count):
                removed += 1
                continue
            new_items.append(item)
        self.lists[key] = deque(new_items)
        return removed


async def test_enqueue_text_job_returns_202_and_polls_queued_without_db() -> None:
    fake_redis = _FakeRedis()
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/jobs/documents",
                json={"title": "Async Guide", "content": "Background worker content."},
            )
            assert res.status_code == 202
            accepted = res.json()
            assert accepted["status"] == "queued"
            assert res.headers["location"] == accepted["status_url"]

            poll = await client.get(accepted["status_url"])
            assert poll.status_code == 200
            assert poll.json()["status"] == "queued"
            assert poll.json()["title"] == "Async Guide"

            stats = await client.get("/api/v1/jobs/queue/stats")
            assert stats.status_code == 200
            assert stats.json() == {"queued_count": 1, "processing_count": 0}


async def test_upload_job_validates_extension_and_empty_files() -> None:
    fake_redis = _FakeRedis()
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            bad_ext = await client.post(
                "/api/v1/jobs/documents/upload",
                files={"file": ("malware.exe", b"binary", "application/octet-stream")},
            )
            assert bad_ext.status_code == 400

            empty = await client.post(
                "/api/v1/jobs/documents/upload",
                files={"file": ("empty.txt", b"", "text/plain")},
            )
            assert empty.status_code == 400

            ok = await client.post(
                "/api/v1/jobs/documents/upload",
                files={"file": ("notes.md", b"# Hello\nAsync upload test.", "text/markdown")},
            )
            assert ok.status_code == 202
            assert len(fake_redis.lists[INGESTION_QUEUE_KEY]) == 1


async def test_worker_processes_file_job_to_completed_and_cleans_payload(monkeypatch) -> None:
    fake_redis = _FakeRedis()
    doc_id = uuid.uuid4()

    async def fake_ingest_document(_session, **kwargs):
        assert "Async upload test." in kwargs["content"]
        doc = SimpleNamespace(
            id=doc_id,
            title=kwargs["title"],
            content_sha256="abc123",
            created_at=datetime.now(UTC),
        )
        return doc, 2, 2, False

    monkeypatch.setattr("app.services.jobs.ingest_document", fake_ingest_document)

    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )

    @asynccontextmanager
    async def fake_session_factory():
        yield SimpleNamespace()

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/jobs/documents/upload",
                files={"file": ("notes.txt", b"Async upload test.", "text/plain")},
            )
            job_id = res.json()["job_id"]

            popped = await pop_next_job_id(fake_redis, timeout_s=1)  # type: ignore[arg-type]
            assert popped == job_id
            assert list(fake_redis.lists[INGESTION_PROCESSING_KEY]) == [job_id]

            final_state = await process_ingestion_job(
                fake_redis,  # type: ignore[arg-type]
                session_factory=fake_session_factory,  # type: ignore[arg-type]
                embedding_client=SimpleNamespace(),  # type: ignore[arg-type]
                settings=_settings(),
                job_id=job_id,
            )
            assert final_state.status == "completed"
            assert final_state.document_id == doc_id
            assert final_state.chunk_count == 2
            assert f"{JOB_PAYLOAD_PREFIX}{job_id}" not in fake_redis.kv
            assert list(fake_redis.lists[INGESTION_PROCESSING_KEY]) == []

            poll = await client.get(f"/api/v1/jobs/{job_id}")
            assert poll.status_code == 200
            assert poll.json()["status"] == "completed"
            assert poll.json()["document_id"] == str(doc_id)


async def test_worker_marks_corrupt_pdf_failed_and_acks_processing_list() -> None:
    fake_redis = _FakeRedis()
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )

    @asynccontextmanager
    async def fake_session_factory():
        yield SimpleNamespace()

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/jobs/documents/upload",
                files={"file": ("broken.pdf", b"not-a-valid-pdf", "application/pdf")},
            )
            job_id = res.json()["job_id"]

            popped = await pop_next_job_id(fake_redis, timeout_s=1)  # type: ignore[arg-type]
            assert popped == job_id

            final_state = await process_ingestion_job(
                fake_redis,  # type: ignore[arg-type]
                session_factory=fake_session_factory,  # type: ignore[arg-type]
                embedding_client=SimpleNamespace(),  # type: ignore[arg-type]
                settings=_settings(),
                job_id=job_id,
            )
            assert final_state.status == "failed"
            assert final_state.error
            assert f"{JOB_PAYLOAD_PREFIX}{job_id}" not in fake_redis.kv
            assert list(fake_redis.lists[INGESTION_PROCESSING_KEY]) == []


async def test_requeue_inflight_jobs_recovers_stranded_jobs() -> None:
    fake_redis = _FakeRedis()
    fake_redis.lists[INGESTION_PROCESSING_KEY] = deque(["job-2", "job-1"])

    recovered = await requeue_inflight_jobs(fake_redis)  # type: ignore[arg-type]
    assert recovered == 2
    assert list(fake_redis.lists[INGESTION_PROCESSING_KEY]) == []
    assert list(fake_redis.lists[INGESTION_QUEUE_KEY]) == ["job-2", "job-1"]


async def test_jobs_fail_closed_when_redis_unconfigured_or_down_and_404_unknown() -> None:
    app_no_redis = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
    )
    async with app_no_redis.router.lifespan_context(app_no_redis):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_no_redis),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/jobs/documents",
                json={"title": "No Redis", "content": "Should fail closed."},
            )
            assert res.status_code == 503

    app_down_redis = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
        redis_client=_FakeRedis(fail_all=True),  # type: ignore[arg-type]
    )
    async with app_down_redis.router.lifespan_context(app_down_redis):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_down_redis),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/jobs/documents",
                json={"title": "Down Redis", "content": "Should fail closed."},
            )
            assert res.status_code == 503

    app_ok_redis = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
        redis_client=_FakeRedis(),  # type: ignore[arg-type]
    )
    async with app_ok_redis.router.lifespan_context(app_ok_redis):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_ok_redis),
            base_url="http://testserver",
        ) as client:
            missing = await client.get("/api/v1/jobs/does-not-exist")
            assert missing.status_code == 404
