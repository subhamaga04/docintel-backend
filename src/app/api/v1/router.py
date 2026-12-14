from fastapi import APIRouter

from app.api.v1 import extract, generate, health

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(generate.router)
api_router.include_router(extract.router)
