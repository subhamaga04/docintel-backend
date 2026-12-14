import logging
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import request_id_ctx

logger = logging.getLogger("app.access")


class RequestContextMiddleware:
    """Pure ASGI middleware for X-Request-ID propagation and latency logging."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Reuse caller's X-Request-ID if present (capped at 64 chars), else generate one
        incoming_id: str | None = None
        for key, value in scope.get("headers", []):
            if key == b"x-request-id":
                candidate = value.decode("latin-1").strip()
                if candidate and len(candidate) <= 64:
                    incoming_id = candidate
                break

        request_id = incoming_id or uuid.uuid4().hex
        token = request_id_ctx.set(request_id)
        start_time = time.perf_counter()
        status_code = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.info(
                "http_request_completed",
                extra={
                    "extra_fields": {
                        "method": scope.get("method"),
                        "path": scope.get("path"),
                        "status_code": status_code,
                        "latency_ms": latency_ms,
                    }
                },
            )
            request_id_ctx.reset(token)
