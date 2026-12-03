"""Pydantic schemas for Module 2: transcript chunking, indexing and retrieval."""

from pydantic import BaseModel, Field

from .transcript import TranscriptSegment


class TranscriptChunk(BaseModel):
    """One semantic chunk of a video transcript, preserving its time range."""

    chunk_id: str = Field(..., description="Stable ID: '<video_id>#<chunk_index>'")
    video_id: str
    chunk_index: int
    text: str
    start: float = Field(..., description="Seconds (first segment start)")
    end: float = Field(..., description="Seconds (last segment end)")
    segment_start_idx: int = Field(..., description="Index of first segment (cleaned list)")
    segment_end_idx: int = Field(..., description="Index of last segment (cleaned list)")


class ScoredChunk(BaseModel):
    """A chunk returned by vector search, with its similarity score."""

    score: float
    chunk: TranscriptChunk
    title: str | None = None


class IngestVideoRequest(BaseModel):
    """Request body for POST /api/videos/ingest."""

    video_url: str = Field(
        ...,
        description="YouTube video URL or bare 11-character video ID",
        examples=["https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
    )
    languages: list[str] | None = Field(
        None, description="Preferred transcript language codes in priority order"
    )
    force: bool = Field(
        False, description="Re-index even if this video is already indexed"
    )


class IngestTranscriptRequest(BaseModel):
    """Request body for POST /api/videos/ingest-transcript (client-extracted)."""

    video_id: str = Field(
        ...,
        min_length=1,
        description="YouTube video ID or URL",
        examples=["dQw4w9WgXcQ"],
    )
    title: str | None = Field(None, description="Optional video title from the tab")
    language: str = Field("Unknown", description="Human-readable language name")
    language_code: str = Field("en", description="BCP-47 language code")
    is_generated: bool = Field(False, description="True if auto-generated captions")
    segments: list[TranscriptSegment] = Field(..., min_length=1)
    force: bool = Field(
        False, description="Re-index even if this video is already indexed"
    )


class IndexResult(BaseModel):
    """Result of indexing one video."""

    video_id: str
    title: str | None
    segment_count: int = Field(..., description="Non-empty segments actually indexed")
    chunk_count: int
    indexed: bool = Field(..., description="False when skipped (already indexed)")


class IndexStatus(BaseModel):
    """Result for GET /api/videos/{video_id}/index."""

    video_id: str
    indexed: bool
    chunk_count: int


class DeleteResult(BaseModel):
    """Result for DELETE /api/videos/{video_id}/index."""

    video_id: str
    deleted: bool
    chunks_removed: int


class VideoSummary(BaseModel):
    """One indexed video as reported by GET /api/videos."""

    video_id: str
    title: str | None
    chunk_count: int
