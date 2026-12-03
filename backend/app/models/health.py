"""Pydantic schemas for service health / config snapshot."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response for GET /api/health."""

    status: str = Field(..., description="Service status")
    service: str = Field(..., description="Service name")
    version: str = Field(..., description="API version")
    embedding_model: str = Field(..., description="Configured Hugging Face embedding model")
    gemini_configured: bool = Field(
        ..., description="Whether a real Gemini API key has been provided (not the placeholder)"
    )
