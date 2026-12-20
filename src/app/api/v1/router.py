from fastapi import APIRouter

from app.api.v1 import documents, extract, generate, health, search, telemetry

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(generate.router)
api_router.include_router(extract.router)
api_router.include_router(telemetry.router)
api_router.include_router(documents.router)
api_router.include_router(search.router)
