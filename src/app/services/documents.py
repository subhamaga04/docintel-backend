import uuid

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppError
from app.models.document import Document, DocumentChunk
from app.services.chunker import chunk_text
from app.services.embeddings import GeminiEmbeddingClient
from app.services.parser import compute_content_hash, normalize_text


class DocumentNotFoundError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            code="DOCUMENT_NOT_FOUND",
            status_code=404,
            retryable=False,
        )


class InvalidDocumentError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            code="INVALID_DOCUMENT",
            status_code=400,
            retryable=False,
        )


async def _count_chunks(session: AsyncSession, document_id: uuid.UUID) -> tuple[int, int]:
    result = await session.execute(
        select(
            func.count(DocumentChunk.id),
            func.count(DocumentChunk.embedding),
        ).where(DocumentChunk.document_id == document_id)
    )
    total_count, embedded_count = result.one()
    return int(total_count), int(embedded_count)


async def ingest_document(
    session: AsyncSession,
    *,
    title: str,
    content: str,
    source: str = "api",
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    embedding_client: GeminiEmbeddingClient | None = None,
) -> tuple[Document, int, int, bool]:
    """Ingests a document idempotently with SHA-256 deduplication and optional vector embedding."""
    normalized = normalize_text(content)
    if not normalized:
        raise InvalidDocumentError("Document content must not be empty after normalization.")

    if chunk_overlap >= chunk_size:
        raise InvalidDocumentError("chunk_overlap must be strictly less than chunk_size.")

    content_hash = compute_content_hash(normalized)

    existing_result = await session.execute(
        select(Document).where(Document.content_sha256 == content_hash)
    )
    existing_doc = existing_result.scalar_one_or_none()
    if existing_doc is not None:
        total_chunks, embedded_chunks = await _count_chunks(session, existing_doc.id)
        return existing_doc, total_chunks, embedded_chunks, True

    chunks = chunk_text(normalized, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise InvalidDocumentError("Document produced zero indexable chunks.")

    # Release read transaction before external HTTP I/O so DB connections aren't held idle.
    await session.rollback()

    vectors: list[list[float]] | None = None
    if embedding_client is not None:
        vectors = await embedding_client.embed_documents(
            [c.content for c in chunks],
            title=title.strip(),
        )

    document = Document(
        title=title.strip(),
        source=source.strip(),
        content_sha256=content_hash,
        metadata_json={
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "char_length": len(normalized),
            "embedding_model": embedding_client.model if embedding_client is not None else None,
        },
    )
    session.add(document)

    try:
        await session.flush()

        chunk_rows = [
            DocumentChunk(
                document_id=document.id,
                chunk_index=c.chunk_index,
                content=c.content,
                metadata_json={"token_count": c.token_count},
                embedding=vectors[idx] if vectors is not None else None,
                search_tsv=func.to_tsvector("english", c.content),
            )
            for idx, c in enumerate(chunks)
        ]
        session.add_all(chunk_rows)
        await session.commit()
        await session.refresh(document)
        embedded_count = len(vectors) if vectors is not None else 0
        return document, len(chunk_rows), embedded_count, False
    except IntegrityError:
        await session.rollback()
        raced = await session.execute(
            select(Document).where(Document.content_sha256 == content_hash)
        )
        existing = raced.scalar_one()
        total_chunks, embedded_chunks = await _count_chunks(session, existing.id)
        return existing, total_chunks, embedded_chunks, True


async def embed_document_chunks(
    session: AsyncSession,
    document_id: uuid.UUID,
    embedding_client: GeminiEmbeddingClient,
) -> tuple[Document, int, int, int]:
    """Idempotently backfills embeddings for chunks of a document where embedding IS NULL."""
    doc_result = await session.execute(select(Document).where(Document.id == document_id))
    document = doc_result.scalar_one_or_none()
    if document is None:
        raise DocumentNotFoundError(f"Document {document_id} was not found.")

    total_chunks, already_embedded = await _count_chunks(session, document.id)
    pending_result = await session.execute(
        select(DocumentChunk.id, DocumentChunk.content)
        .where(
            DocumentChunk.document_id == document.id,
            DocumentChunk.embedding.is_(None),
        )
        .order_by(DocumentChunk.chunk_index.asc())
    )
    pending_rows = pending_result.all()
    if not pending_rows:
        return document, total_chunks, 0, already_embedded

    pending_ids = [row[0] for row in pending_rows]
    pending_texts = [row[1] for row in pending_rows]
    doc_title = document.title

    await session.rollback()

    vectors = await embedding_client.embed_documents(pending_texts, title=doc_title)

    chunks_to_update = (
        (await session.execute(select(DocumentChunk).where(DocumentChunk.id.in_(pending_ids))))
        .scalars()
        .all()
    )
    chunk_by_id = {chunk.id: chunk for chunk in chunks_to_update}

    updated = 0
    for chunk_id, vector in zip(pending_ids, vectors, strict=True):
        chunk = chunk_by_id.get(chunk_id)
        if chunk is not None:
            chunk.embedding = vector
            updated += 1

    await session.commit()
    return document, total_chunks, updated, already_embedded + updated


async def list_documents(
    session: AsyncSession,
    *,
    limit: int = 20,
    offset: int = 0,
) -> tuple[int, list[tuple[Document, int]]]:
    total_result = await session.execute(select(func.count(Document.id)))
    total = int(total_result.scalar_one())

    stmt = (
        select(Document, func.count(DocumentChunk.id).label("chunk_count"))
        .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
        .group_by(Document.id)
        .order_by(Document.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = (await session.execute(stmt)).all()
    return total, [(row[0], int(row[1])) for row in rows]


async def get_document_with_chunks(
    session: AsyncSession,
    document_id: uuid.UUID,
) -> tuple[Document, list[DocumentChunk]]:
    doc_result = await session.execute(select(Document).where(Document.id == document_id))
    document = doc_result.scalar_one_or_none()
    if document is None:
        raise DocumentNotFoundError(f"Document {document_id} was not found.")

    chunks_result = await session.execute(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index.asc())
    )
    return document, list(chunks_result.scalars().all())


async def delete_document(session: AsyncSession, document_id: uuid.UUID) -> None:
    doc_result = await session.execute(select(Document).where(Document.id == document_id))
    document = doc_result.scalar_one_or_none()
    if document is None:
        raise DocumentNotFoundError(f"Document {document_id} was not found.")

    await session.delete(document)
    await session.commit()
