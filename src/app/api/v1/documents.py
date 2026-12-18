import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import enforce_rate_limit, get_db_session
from app.core.logging import request_id_ctx
from app.schemas.documents import (
    ChunkPreview,
    DocumentDetailResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentSummary,
)
from app.services.documents import (
    InvalidDocumentError,
    delete_document,
    get_document_with_chunks,
    ingest_document,
    list_documents,
)
from app.services.parser import DocumentParseError, extract_text_from_bytes

router = APIRouter(prefix="/documents", tags=["documents"])

DBSession = Annotated[AsyncSession, Depends(get_db_session)]


@router.post(
    "",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def create_document(
    payload: DocumentIngestRequest,
    db_session: DBSession,
) -> DocumentIngestResponse:
    document, chunk_count, deduplicated = await ingest_document(
        db_session,
        title=payload.title,
        content=payload.content,
        source=payload.source,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    return DocumentIngestResponse(
        request_id=request_id_ctx.get(),
        document_id=document.id,
        title=document.title,
        content_hash=document.content_sha256,
        chunk_count=chunk_count,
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
    db_session: DBSession,
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str | None, Form()] = None,
    chunk_size: Annotated[int, Form(ge=100, le=8000)] = 1000,
    chunk_overlap: Annotated[int, Form(ge=0, le=2000)] = 150,
) -> DocumentIngestResponse:
    filename = file.filename or "upload.txt"
    raw_bytes = await file.read()
    try:
        extracted_text = extract_text_from_bytes(filename=filename, raw_bytes=raw_bytes)
    except DocumentParseError as exc:
        raise InvalidDocumentError(str(exc)) from exc

    resolved_title = (title or filename).strip() or "Untitled Document"
    document, chunk_count, deduplicated = await ingest_document(
        db_session,
        title=resolved_title[:255],
        content=extracted_text,
        source=f"upload:{filename}"[:512],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return DocumentIngestResponse(
        request_id=request_id_ctx.get(),
        document_id=document.id,
        title=document.title,
        content_hash=document.content_sha256,
        chunk_count=chunk_count,
        deduplicated=deduplicated,
        created_at=document.created_at,
    )


@router.get("", response_model=DocumentListResponse)
async def get_documents(
    db_session: DBSession,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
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
    db_session: DBSession,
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
            )
            for c in chunks
        ],
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_document(
    document_id: uuid.UUID,
    db_session: DBSession,
) -> None:
    await delete_document(db_session, document_id)
