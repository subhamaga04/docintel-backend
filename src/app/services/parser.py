import hashlib
import io
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB safety cap


class DocumentParseError(ValueError):
    """Raised when an uploaded document cannot be decoded or is empty."""


def normalize_text(raw: str) -> str:
    """Normalizes line endings, strips null bytes, and collapses excessive blank lines."""
    cleaned = raw.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def compute_content_hash(normalized_text: str) -> str:
    """Returns a deterministic SHA-256 hex digest of normalized document text."""
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def extract_text_from_bytes(*, filename: str, raw_bytes: bytes) -> str:
    """Extracts and normalizes text from .txt, .md, or .pdf uploads."""
    if not raw_bytes:
        raise DocumentParseError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise DocumentParseError(
            f"Uploaded file exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )

    lower_name = filename.lower().strip()
    if lower_name.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
        except (PdfReadError, Exception) as exc:
            raise DocumentParseError("Failed to parse PDF document.") from exc
        normalized = normalize_text("\n\n".join(pages))
    elif lower_name.endswith((".txt", ".md", ".markdown")):
        try:
            decoded = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentParseError("Text file must be valid UTF-8.") from exc
        normalized = normalize_text(decoded)
    else:
        raise DocumentParseError("Unsupported file type. Allowed extensions: .pdf, .txt, .md")

    if not normalized:
        raise DocumentParseError("No extractable text found in document.")
    return normalized
