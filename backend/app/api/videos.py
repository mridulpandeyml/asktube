"""Module 1 & 2 endpoints: extraction, indexing, index status and admin."""

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from ..models.chunk import (
    DeleteResult,
    IndexResult,
    IndexStatus,
    IngestTranscriptRequest,
    IngestVideoRequest,
    VideoSummary,
)
from ..models.transcript import ExtractVideoRequest, VideoMetadata, VideoTranscript
from ..services import indexing, transcript as transcript_service

router = APIRouter(prefix="/api/videos", tags=["videos"])


@router.post("/extract", response_model=VideoTranscript)
async def extract_video(payload: ExtractVideoRequest) -> VideoTranscript:
    """Extract the video ID, metadata and timestamped transcript for a YouTube URL/ID."""
    return await transcript_service.extract_video(
        payload.video_url, languages=payload.languages
    )


@router.post("/ingest", response_model=IndexResult)
async def ingest_video(payload: IngestVideoRequest) -> IndexResult:
    """Extract a video's transcript and index it into Qdrant for retrieval."""
    transcript = await transcript_service.extract_video(
        payload.video_url, languages=payload.languages
    )
    return await run_in_threadpool(indexing.index_video, transcript, force=payload.force)


@router.post("/ingest-transcript", response_model=IndexResult)
async def ingest_transcript(payload: IngestTranscriptRequest) -> IndexResult:
    """Index pre-extracted transcript segments (e.g. from the Chrome extension)."""
    video_id = transcript_service.extract_video_id(payload.video_id)
    duration = max((seg.end for seg in payload.segments), default=0.0)
    transcript = VideoTranscript(
        video_id=video_id,
        metadata=VideoMetadata(video_id=video_id, title=payload.title),
        language=payload.language,
        language_code=payload.language_code,
        is_generated=payload.is_generated,
        segment_count=len(payload.segments),
        duration=duration,
        segments=payload.segments,
    )
    return await run_in_threadpool(indexing.index_video, transcript, force=payload.force)


@router.get("/{video_id}/index", response_model=IndexStatus)
async def video_index_status(video_id: str) -> IndexStatus:
    """Report whether a video is indexed and how many chunks it has."""
    indexed = await run_in_threadpool(indexing.is_indexed, video_id)
    chunk_count = await run_in_threadpool(indexing.count_video, video_id)
    return IndexStatus(video_id=video_id, indexed=indexed, chunk_count=chunk_count)


@router.delete("/{video_id}/index", response_model=DeleteResult)
async def delete_video_index(video_id: str) -> DeleteResult:
    """Drop a video's indexed chunks (it can be re-ingested later)."""
    normalized = transcript_service.extract_video_id(video_id)
    removed = await run_in_threadpool(indexing.delete_video, normalized)
    return DeleteResult(
        video_id=normalized, deleted=removed > 0, chunks_removed=removed
    )


@router.get("", response_model=list[VideoSummary])
async def list_videos() -> list[VideoSummary]:
    """List every indexed video with its title and chunk count."""
    return await run_in_threadpool(indexing.list_videos)
