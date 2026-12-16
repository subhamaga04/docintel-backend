import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import request_id_ctx
from app.schemas.common import ErrorDetail, ErrorResponse

logger = logging.getLogger("app.exceptions")


class AppError(Exception):
    """Base domain exception mapped to our unified JSON error envelope."""

    def __init__(
        self,
        message: str,
        code: str,
        status_code: int = 500,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


class UpstreamLLMError(AppError):
    def __init__(
        self,
        message: str = "Upstream LLM provider returned an error.",
        status_code: int = 502,
        retryable: bool = False,
    ) -> None:
        super().__init__(
            message=message,
            code="UPSTREAM_LLM_ERROR",
            status_code=status_code,
            retryable=retryable,
        )


class UpstreamTimeoutError(AppError):
    def __init__(
        self,
        message: str = "Upstream LLM provider timed out.",
    ) -> None:
        super().__init__(
            message=message,
            code="UPSTREAM_TIMEOUT",
            status_code=504,
            retryable=True,
        )


class UpstreamRateLimitError(AppError):
    def __init__(
        self,
        message: str = "Upstream LLM rate limit exceeded. Please retry shortly.",
    ) -> None:
        super().__init__(
            message=message,
            code="UPSTREAM_RATE_LIMITED",
            status_code=429,
            retryable=True,
        )


class StructuredOutputError(AppError):
    def __init__(
        self,
        message: str = "Upstream LLM output did not match the required schema.",
    ) -> None:
        super().__init__(
            message=message,
            code="STRUCTURED_OUTPUT_ERROR",
            status_code=502,
            retryable=False,
        )


class DatabaseUnavailableError(AppError):
    def __init__(
        self,
        message: str = "Database service is currently unavailable.",
    ) -> None:
        super().__init__(
            message=message,
            code="DATABASE_UNAVAILABLE",
            status_code=503,
            retryable=True,
        )


class UnauthorizedError(AppError):
    def __init__(
        self,
        message: str = "Missing or invalid API key.",
    ) -> None:
        super().__init__(
            message=message,
            code="UNAUTHORIZED",
            status_code=401,
            retryable=False,
        )


class RateLimitExceededError(AppError):
    def __init__(
        self,
        retry_after_seconds: int,
        headers: dict[str, str] | None = None,
        message: str = "Rate limit exceeded. Please retry later.",
    ) -> None:
        super().__init__(
            message=message,
            code="RATE_LIMIT_EXCEEDED",
            status_code=429,
            retryable=True,
        )
        merged = dict(headers or {})
        merged["Retry-After"] = str(max(1, retry_after_seconds))
        self.headers = merged


def _error_json(
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=request_id_ctx.get(),
            details=details,
        )
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(exclude_none=True))


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized = [
            {
                "field": ".".join(str(part) for part in err.get("loc", [])),
                "message": err.get("msg", "Invalid value"),
            }
            for err in exc.errors()
        ]
        return _error_json(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            details=sanitized,
        )

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        logger.warning(
            "app_error",
            extra={"extra_fields": {"code": exc.code, "status_code": exc.status_code}},
        )
        response = _error_json(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
        )
        for header_name, header_value in (getattr(exc, "headers", None) or {}).items():
            response.headers[header_name] = header_value
        return response

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_json(
            status_code=exc.status_code,
            code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception")
        return _error_json(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
        )
