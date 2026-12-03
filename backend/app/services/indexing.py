"""Module 2: end-to-end indexing (clean -> chunk -> embed -> store)."""

from __future__ import annotations

import logging

from ..config import get_settings
from ..models.chunk import IndexResult, VideoSummary
from ..models.transcript import VideoTranscript
from .chunking import chunk_segments
from .cleaning import clean_segments
from .embeddings import get_embedder
from .vector_store import get_vector_store

logger = logging.getLogger(__name__)


def index_video(transcript: VideoTranscript, *, force: bool = False) -> IndexResult:
    """Index one video's transcript into Qdrant.

    Skips work if the video is already indexed (unless ``force=True``), so the
    operation is cheap to call repeatedly.
    """
    settings = get_settings()
    store = get_vector_store()
    video_id = transcript.video_id
    title = transcript.metadata.title

    if not force and store.is_indexed(video_id):
        logger.info("Video %s already indexed; skipping", video_id)
        return IndexResult(
            video_id=video_id,
            title=title,
            segment_count=len(clean_segments(transcript.segments)),
            chunk_count=store.count_video(video_id),
            indexed=False,
        )

    # 1. Clean + drop empty segments (timestamps preserved)
    segments = clean_segments(transcript.segments)
    # 2. Chunk with overlap, keeping each chunk's time range
    chunks = chunk_segments(
        segments,
        video_id,
        chunk_size=settings.chunk_size_chars,
        overlap=settings.chunk_overlap_chars,
    )
    if not chunks:
        return IndexResult(
            video_id=video_id,
            title=title,
            segment_count=0,
            chunk_count=0,
            indexed=False,
        )

    # 3. Embed chunk texts (batch, normalized)
    embedder = get_embedder(settings.embedding_model)
    vectors = embedder.embed_texts([chunk.text for chunk in chunks])

    # 4. Upsert into Qdrant (idempotent per video)
    store.index_video(video_id, title, chunks, vectors)

    return IndexResult(
        video_id=video_id,
        title=title,
        segment_count=len(segments),
        chunk_count=len(chunks),
        indexed=True,
    )


def is_indexed(video_id: str) -> bool:
    return get_vector_store().is_indexed(video_id)


def count_video(video_id: str) -> int:
    return get_vector_store().count_video(video_id)


def delete_video(video_id: str) -> int:
    """Drop a video's indexed chunks; returns how many were removed."""
    store = get_vector_store()
    removed = store.count_video(video_id)
    store.delete_video(video_id)
    return removed


def list_videos() -> list[VideoSummary]:
    return get_vector_store().list_videos()
