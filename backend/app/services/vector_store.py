"""Module 2: Qdrant vector store for transcript chunks (video-scoped retrieval)."""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from typing import Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from ..config import get_settings
from ..models.chunk import ScoredChunk, TranscriptChunk, VideoSummary

logger = logging.getLogger(__name__)


class VectorStore:
    """Thin wrapper over Qdrant: one collection, payload = chunk + metadata."""

    def __init__(self, client: QdrantClient, collection_name: str, vector_size: int) -> None:
        self.client = client
        self.collection_name = collection_name
        self.vector_size = vector_size

    def ensure_collection(self) -> None:
        """Create the collection (Cosine, fixed vector size) if missing."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size, distance=Distance.COSINE
                ),
            )
            logger.info(
                "Created Qdrant collection %s (size=%d, cosine)",
                self.collection_name,
                self.vector_size,
            )

    @staticmethod
    def _video_filter(video_id: str) -> Filter:
        """Qdrant filter restricting results to a single video."""
        return Filter(
            must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))]
        )

    def count_video(self, video_id: str) -> int:
        """Number of indexed chunks for one video (0 if collection missing)."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        result = self.client.count(
            self.collection_name,
            count_filter=self._video_filter(video_id),
            exact=True,
        )
        return int(result.count)

    def is_indexed(self, video_id: str) -> bool:
        return self.count_video(video_id) > 0

    def index_video(
        self,
        video_id: str,
        title: str | None,
        chunks: Sequence[TranscriptChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        """Idempotently index one video: drop its old points, then upsert new ones."""
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks ({len(chunks)}) and vectors ({len(vectors)}) must align"
            )

        self.ensure_collection()
        # Idempotent: re-indexing replaces this video's points instead of duplicating.
        self.client.delete(
            self.collection_name,
            points_selector=self._video_filter(video_id),
            wait=True,
        )

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                vector=list(vector),
                payload={
                    # TranscriptChunk fields (reconstructed verbatim on read)
                    "chunk_id": chunk.chunk_id,
                    "video_id": chunk.video_id,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "start": chunk.start,
                    "end": chunk.end,
                    "segment_start_idx": chunk.segment_start_idx,
                    "segment_end_idx": chunk.segment_end_idx,
                    # video metadata for context/citations
                    "title": title,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        if points:
            self.client.upsert(self.collection_name, points=points, wait=True)
        logger.info("Indexed %d chunks for video %s", len(points), video_id)
        return len(points)

    def delete_video(self, video_id: str) -> None:
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            self.collection_name,
            points_selector=self._video_filter(video_id),
            wait=True,
        )

    def list_videos(self) -> list[VideoSummary]:
        """All indexed videos with title + chunk count (sorted by video_id).

        Scans the collection once, aggregating chunks per video. Payloads are
        limited to ``video_id``/``title`` so the scan stays cheap.
        """
        if not self.client.collection_exists(self.collection_name):
            return []
        summaries: dict[str, VideoSummary] = {}
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=["video_id", "title"],
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                video_id = payload.get("video_id")
                if not video_id:
                    continue
                summary = summaries.get(video_id)
                if summary is None:
                    summaries[video_id] = VideoSummary(
                        video_id=video_id,
                        title=payload.get("title"),
                        chunk_count=1,
                    )
                else:
                    summary.chunk_count += 1
            if offset is None:
                break
        return [summaries[video_id] for video_id in sorted(summaries)]

    def search(
        self,
        video_id: str,
        query_vector: Sequence[float],
        top_k: int = 6,
        score_threshold: float | None = None,
    ) -> list[ScoredChunk]:
        """Semantic search restricted to one video, best score first."""
        if not self.client.collection_exists(self.collection_name):
            return []
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=self._video_filter(video_id),
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [
            ScoredChunk(
                score=float(point.score),
                # payload contains exactly the TranscriptChunk fields + "title"
                chunk=TranscriptChunk(**point.payload),
                title=point.payload.get("title"),
            )
            for point in response.points
        ]


@lru_cache
def get_vector_store() -> VectorStore:
    """Cached vector store bound to the configured Qdrant server (or embedded mode)."""
    settings = get_settings()
    if settings.qdrant_path:
        # Dev/local mode without a Docker server.
        client = (
            QdrantClient(location=":memory:")
            if settings.qdrant_path == ":memory:"
            else QdrantClient(path=settings.qdrant_path)
        )
    else:
        client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    return VectorStore(client, settings.qdrant_collection, settings.embedding_dim)
