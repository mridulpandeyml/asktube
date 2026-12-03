"""Chunking sweep: score retrieval quality for several chunk sizes, in memory.

This does not touch Qdrant: chunks are built from the transcript, embedded and
ranked with cosine similarity. It answers "would a different chunk size improve
recall?" without re-indexing the store.
"""

from __future__ import annotations

from typing import Sequence

from pydantic import BaseModel, Field

from ..models.chunk import ScoredChunk
from ..models.transcript import VideoTranscript
from ..services.chunking import chunk_segments
from ..services.cleaning import clean_segments
from .metrics import retrieval_metrics
from .models import EvalItem

DEFAULT_SIZES: tuple[int, ...] = (800, 1200, 1600)
DEFAULT_OVERLAP_RATIO = 0.15


class ChunkingSweepResult(BaseModel):
    """Retrieval quality for one chunk size."""

    chunk_size: int
    overlap: int
    chunk_count: int
    top_k: int
    items: int = 0
    recall_at_k: float | None = None
    mrr: float | None = None
    hit_at_k: float | None = None
    precision_at_k: float | None = None


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return float(sum(a * b for a, b in zip(left, right)))


def _mean(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def sweep_chunking(
    transcript: VideoTranscript,
    items: Sequence[EvalItem],
    embedder,
    *,
    sizes: Sequence[int] = DEFAULT_SIZES,
    top_k: int = 6,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    tolerance: float = 0.0,
) -> list[ChunkingSweepResult]:
    """Evaluate retrieval for each chunk size on this video's labeled items.

    Items belonging to other videos are ignored.
    """
    video_items = [
        item
        for item in items
        if item.video_id == transcript.video_id and item.answerable
    ]
    segments = clean_segments(transcript.segments)
    results: list[ChunkingSweepResult] = []

    for size in sizes:
        overlap = int(size * overlap_ratio)
        chunks = chunk_segments(
            segments,
            transcript.video_id,
            chunk_size=size,
            overlap=overlap,
        )
        vectors = embedder.embed_texts([chunk.text for chunk in chunks])

        scores = []
        for item in video_items:
            query = embedder.embed_query(item.question)
            ranked = sorted(
                zip(chunks, vectors),
                key=lambda pair: _dot(query, pair[1]),
                reverse=True,
            )[:top_k]
            hits = [
                ScoredChunk(score=_dot(query, vector), chunk=chunk)
                for chunk, vector in ranked
            ]
            scores.append(retrieval_metrics(hits, item, top_k, tolerance))

        results.append(
            ChunkingSweepResult(
                chunk_size=size,
                overlap=overlap,
                chunk_count=len(chunks),
                top_k=top_k,
                items=len(video_items),
                recall_at_k=_mean([score.recall_at_k for score in scores]),
                mrr=_mean([score.mrr for score in scores]),
                hit_at_k=_mean([score.hit_at_k for score in scores]),
                precision_at_k=_mean(
                    [score.precision_at_k for score in scores]
                ),
            )
        )
    return results


__all__ = ["DEFAULT_SIZES", "ChunkingSweepResult", "sweep_chunking"]
