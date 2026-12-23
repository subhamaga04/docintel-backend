import argparse
import asyncio
import logging
import signal

import httpx
from redis.exceptions import RedisError

from app.core.config import Settings, get_settings
from app.core.database import create_db_engine, create_session_factory
from app.core.logging import configure_logging
from app.core.redis import create_redis_client
from app.services.embeddings import GeminiEmbeddingClient
from app.services.jobs import (
    pop_next_job_id,
    process_ingestion_job,
    requeue_inflight_jobs,
)

logger = logging.getLogger("app.worker")


async def run_worker(
    settings: Settings | None = None,
    *,
    poll_timeout_s: int = 5,
    once: bool = False,
) -> int:
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    if resolved_settings.database_url is None:
        raise RuntimeError("DATABASE_URL must be configured to run the ingestion worker.")
    if resolved_settings.redis_url is None:
        raise RuntimeError("REDIS_URL must be configured to run the ingestion worker.")

    db_engine = create_db_engine(resolved_settings)
    session_factory = create_session_factory(db_engine)
    redis_client = create_redis_client(
        resolved_settings,
        socket_timeout=max(float(poll_timeout_s) + 5.0, 15.0),
    )
    http_client = httpx.AsyncClient(
        base_url=str(resolved_settings.gemini_base_url).rstrip("/") + "/",
        timeout=httpx.Timeout(
            connect=resolved_settings.http_connect_timeout_s,
            read=resolved_settings.http_read_timeout_s,
            write=10.0,
            pool=5.0,
        ),
        headers={"Content-Type": "application/json"},
    )
    embedding_client = GeminiEmbeddingClient(
        http_client=http_client,
        api_key=resolved_settings.gemini_api_key.get_secret_value(),
        output_dimensionality=resolved_settings.embedding_dimensions,
        max_batch_size=resolved_settings.embedding_batch_size,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows loops lack add_signal_handler; Ctrl+C raises KeyboardInterrupt.
            pass

    processed_count = 0
    try:
        recovered = await requeue_inflight_jobs(redis_client)
        logger.info(
            "worker_started",
            extra={"extra_fields": {"recovered_inflight_jobs": recovered}},
        )

        while not stop_event.is_set():
            try:
                job_id = await pop_next_job_id(redis_client, timeout_s=poll_timeout_s)
            except RedisError as exc:
                logger.warning(
                    "worker_redis_poll_error",
                    extra={"extra_fields": {"error": str(exc)[:200]}},
                )
                if once:
                    break
                await asyncio.sleep(1.0)
                continue

            if job_id is None:
                if once:
                    break
                continue

            await process_ingestion_job(
                redis_client,
                session_factory=session_factory,
                embedding_client=embedding_client,
                settings=resolved_settings,
                job_id=job_id,
            )
            processed_count += 1
            if once:
                break
    finally:
        await redis_client.aclose()
        await db_engine.dispose()
        await http_client.aclose()
        logger.info(
            "worker_stopped",
            extra={"extra_fields": {"processed_count": processed_count}},
        )

    return processed_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Run docintel-backend async ingestion worker.")
    parser.add_argument("--poll-timeout", type=int, default=5)
    parser.add_argument("--once", action="store_true", help="Process at most one job and exit.")
    args = parser.parse_args()

    try:
        asyncio.run(run_worker(poll_timeout_s=args.poll_timeout, once=args.once))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
