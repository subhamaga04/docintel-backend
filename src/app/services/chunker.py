from dataclasses import dataclass

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True, slots=True)
class TextChunk:
    chunk_index: int
    content: str
    token_count: int


def estimate_token_count(text: str) -> int:
    """Fast, dependency-free token estimate (~4 chars/token for English/code)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _split_recursive(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        return [
            text[i : i + chunk_size]
            for i in range(0, len(text), chunk_size)
            if text[i : i + chunk_size].strip()
        ]

    sep = separators[0]
    remaining_seps = separators[1:]
    parts = text.split(sep)

    if len(parts) == 1:
        return _split_recursive(text, chunk_size, remaining_seps)

    segments: list[str] = []
    current = ""

    for part in parts:
        piece = part.strip()
        if not piece:
            continue

        candidate = f"{current}{sep}{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            segments.append(current)
            current = ""

        if len(piece) <= chunk_size:
            current = piece
        else:
            segments.extend(_split_recursive(piece, chunk_size, remaining_seps))

    if current:
        segments.append(current)

    return segments


def chunk_text(
    text: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Splits text into overlapping, boundary-aware chunks for RAG indexing."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    base_segments = _split_recursive(cleaned, chunk_size, DEFAULT_SEPARATORS)
    if not base_segments:
        return []

    chunks: list[TextChunk] = []
    for idx, segment in enumerate(base_segments):
        if idx == 0 or chunk_overlap == 0:
            content = segment
        else:
            prev_tail = base_segments[idx - 1][-chunk_overlap:].lstrip()
            merged = f"{prev_tail} {segment}".strip() if prev_tail else segment
            content = merged[: chunk_size + chunk_overlap]

        chunks.append(
            TextChunk(
                chunk_index=idx,
                content=content,
                token_count=estimate_token_count(content),
            )
        )

    return chunks
