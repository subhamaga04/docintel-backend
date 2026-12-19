import asyncio
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status

from app.api.deps import (
    DBSessionDep,
    EmbeddingClientDep,
    enforce_rate_limit,
    get_app_settings,
)
from app.core.config import Settings
from app.core.logging import request_id_ctx
from app.schemas.documents import (
    ChunkPreview,
    DocumentDetailResponse,
    DocumentEmbedResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentSummary,
)
from app.services.documents import (
    InvalidDocumentError,
    delete_document,
    embed_document_chunks,
    get_document_with_chunks,
    ingest_document,
    list_documents,
)
from app.services.parser import DocumentParseError, extract_text_from_bytes

router = APIRouter(prefix="/documents", tags=["documents"])

SettingsDep = Annotated[Settings, Depends(get_app_settings)]


@router.post(
    "",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def create_document(
    payload: DocumentIngestRequest,
    db_session: DBSessionDep,
    embedding_client: EmbeddingClientDep,
    settings: SettingsDep,
) -> DocumentIngestResponse:
    active_embedder = embedding_client if settings.embed_on_ingest else None
    document, chunk_count, embedded_count, deduplicated = await ingest_document(
        db_session,
        title=payload.title,
        content=payload.content,
        source=payload.source,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
        embedding_client=active_embedder,
    )
    return DocumentIngestResponse(
        request_id=request_id_ctx.get(),
        document_id=document.id,
        title=document.title,
        content_hash=document.content_sha256,
        chunk_count=chunk_count,
        embedded_chunk_count=embedded_count,
        deduplicated=deduplicated,
        created_at=document.created_at,
    )


@router.post(
    "/upload",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def upload_document(
    db_session: DBSessionDep,
    embedding_client: EmbeddingClientDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str | None, Form()] = None,
    chunk_size: Annotated[int, Form(ge=100, le=8000)] = 1000,
    chunk_overlap: Annotated[int, Form(ge=0, le=2000)] = 150,
) -> DocumentIngestResponse:
    filename = file.filename or "upload.txt"
    raw_bytes = await file.read()
    try:
        extracted_text = await asyncio.to_thread(
            extract_text_from_bytes,
            filename=filename,
            raw_bytes=raw_bytes,
        )
    except DocumentParseError as exc:
        raise InvalidDocumentError(str(exc)) from exc

    resolved_title = (title or filename).strip() or "Untitled Document"
    active_embedder = embedding_client if settings.embed_on_ingest else None
    document, chunk_count, embedded_count, deduplicated = await ingest_document(
        db_session,
        title=resolved_title[:255],
        content=extracted_text,
        source=f"upload:{filename}"[:512],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_client=active_embedder,
    )
    return DocumentIngestResponse(
        request_id=request_id_ctx.get(),
        document_id=document.id,
        title=document.title,
        content_hash=document.content_sha256,
        chunk_count=chunk_count,
        embedded_chunk_count=embedded_count,
        deduplicated=deduplicated,
        created_at=document.created_at,
    )


@router.post(
    "/{document_id}/embed",
    response_model=DocumentEmbedResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def backfill_document_embeddings(
    document_id: uuid.UUID,
    db_session: DBSessionDep,
    embedding_client: EmbeddingClientDep,
) -> DocumentEmbedResponse:
    document, total_chunks, newly_embedded, total_embedded = await embed_document_chunks(
        db_session,
        document_id,
        embedding_client,
    )
    return DocumentEmbedResponse(
        request_id=request_id_ctx.get(),
        document_id=document.id,
        embedding_model=embedding_client.model,
        dimensions=embedding_client.output_dimensionality,
        total_chunks=total_chunks,
        newly_embedded=newly_embedded,
        total_embedded=total_embedded,
    )


@router.get("", response_model=DocumentListResponse)
async def get_documents(
    db_session: DBSessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    total, rows = await list_documents(db_session, limit=limit, offset=offset)
    return DocumentListResponse(
        total=total,
        documents=[
            DocumentSummary(
                document_id=doc.id,
                title=doc.title,
                content_hash=doc.content_sha256,
                chunk_count=count,
                created_at=doc.created_at,
            )
            for doc, count in rows
        ],
    )


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(
    document_id: uuid.UUID,
    db_session: DBSessionDep,
) -> DocumentDetailResponse:
    document, chunks = await get_document_with_chunks(db_session, document_id)
    return DocumentDetailResponse(
        document_id=document.id,
        title=document.title,
        content_hash=document.content_sha256,
        chunk_count=len(chunks),
        created_at=document.created_at,
        chunks=[
            ChunkPreview(
                chunk_index=c.chunk_index,
                content=c.content,
                token_count=int((c.metadata_json or {}).get("token_count", 0)),
                has_embedding=c.embedding is not None,
            )
            for c in chunks
        ],
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_document(
    document_id: uuid.UUID,
    db_session: DBSessionDep,
) -> None:
    await delete_document(db_session, document_id)
