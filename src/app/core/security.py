import hashlib
import hmac

from fastapi import Request

from app.core.config import Settings
from app.core.exceptions import UnauthorizedError


def verify_api_key_header(api_key: str | None, settings: Settings) -> str | None:
    """Validates X-API-Key using constant-time comparison when API_KEYS is configured."""
    allowed_keys = settings.parsed_api_keys
    if not allowed_keys:
        return api_key

    if not api_key:
        raise UnauthorizedError("Missing X-API-Key header.")

    for candidate in allowed_keys:
        if hmac.compare_digest(api_key, candidate):
            return api_key

    raise UnauthorizedError("Invalid X-API-Key header.")


def get_rate_limit_subject(request: Request, api_key: str | None) -> str:
    """Identifies the caller by hashed API key (never raw) or client IP."""
    if api_key:
        digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
        return f"key:{digest}"

    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        client_ip = forwarded_for.split(",")[0].strip()
        if client_ip:
            return f"ip:{client_ip}"

    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"
