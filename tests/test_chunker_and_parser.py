import pytest

from app.services.chunker import chunk_text, estimate_token_count
from app.services.parser import (
    DocumentParseError,
    compute_content_hash,
    extract_text_from_bytes,
    normalize_text,
)


def test_normalize_and_hash_are_deterministic_across_line_endings() -> None:
    a = normalize_text("Line 1\r\n\r\n\r\nLine 2   \r\n")
    b = normalize_text("Line 1\n\nLine 2\n")
    assert a == "Line 1\n\nLine 2"
    assert a == b
    assert compute_content_hash(a) == compute_content_hash(b)


def test_extract_text_from_utf8_markdown() -> None:
    raw = b"# Title\r\n\r\nHello world from Day 6.\n"
    extracted = extract_text_from_bytes(filename="notes.md", raw_bytes=raw)
    assert extracted == "# Title\n\nHello world from Day 6."


def test_extract_text_rejects_unsupported_extension_and_corrupt_pdf() -> None:
    with pytest.raises(DocumentParseError, match="Unsupported file type"):
        extract_text_from_bytes(filename="malware.exe", raw_bytes=b"abc")

    with pytest.raises(DocumentParseError, match="Failed to parse PDF"):
        extract_text_from_bytes(filename="broken.pdf", raw_bytes=b"not-a-real-pdf")

    with pytest.raises(DocumentParseError, match="empty"):
        extract_text_from_bytes(filename="empty.txt", raw_bytes=b"")


def test_chunk_text_preserves_paragraphs_and_applies_overlap() -> None:
    para1 = "FastAPI uses ASGI and lifespan context managers for shared connection pools."
    para2 = "PostgreSQL with pgvector stores 768-dimensional embeddings alongside tsvector."
    para3 = "Redis Lua scripts enforce atomic rate limiting in a single network round-trip."
    doc = f"{para1}\n\n{para2}\n\n{para3}"

    chunks = chunk_text(doc, chunk_size=100, chunk_overlap=25)

    assert len(chunks) == 3
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert chunks[0].content == para1
    assert para1[-25:].lstrip() in chunks[1].content
    assert para2 in chunks[1].content
    assert all(c.token_count == estimate_token_count(c.content) for c in chunks)


def test_chunk_text_hard_splits_giant_unbroken_token_and_validates_args() -> None:
    giant = "A" * 250
    chunks = chunk_text(giant, chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 3
    assert chunks[0].content == "A" * 100

    with pytest.raises(ValueError, match="strictly less than chunk_size"):
        chunk_text("hello", chunk_size=100, chunk_overlap=100)
