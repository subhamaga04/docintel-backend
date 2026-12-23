from fastapi import APIRouter

from app.api.v1 import documents, extract, generate, health, jobs, query, search, telemetry
from app.api.v1 import eval as eval_api

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(generate.router)
api_router.include_router(extract.router)
api_router.include_router(telemetry.router)
api_router.include_router(documents.router)
api_router.include_router(search.router)
api_router.include_router(query.router)
api_router.include_router(eval_api.router)
api_router.include_router(jobs.router)
