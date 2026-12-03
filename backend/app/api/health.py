"""Health check endpoint."""

from fastapi import APIRouter

from ..config import APP_VERSION, get_settings
from ..models.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service="askTube",
        version=APP_VERSION,
        embedding_model=settings.embedding_model,
        gemini_configured=settings.gemini_configured,
    )
