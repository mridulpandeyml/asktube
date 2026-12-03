"""Integration tests for the indexing pipeline (clean -> chunk -> embed -> store)."""

from unittest.mock import patch

from qdrant_client import QdrantClient

from backend.app.models.transcript import TranscriptSegment, VideoMetadata, VideoTranscript
from backend.app.services import indexing
from backend.app.services.vector_store import VectorStore


class FakeEmbedder:
    """Deterministic embedder: vector = [len(text), 0, 0] (3-dim)."""

    dimension = 3

    def embed_texts(self, texts):
        return [[float(len(text)), 0.0, 0.0] for text in texts]

    def embed_query(self, query):
        return self.embed_texts([query])[0]


def make_transcript(video_id: str = "vidA", segment_count: int = 10) -> VideoTranscript:
    segments = [
        TranscriptSegment(
            text=f"segment number {i} about a topic",
            start=float(i),
            end=float(i + 1),
            duration=1.0,
        )
        for i in range(segment_count)
    ]
    return VideoTranscript(
        video_id=video_id,
        metadata=VideoMetadata(video_id=video_id, title="Test Video"),
        language="English",
        language_code="en",
        is_generated=False,
        segment_count=len(segments),
        duration=float(segment_count),
        segments=segments,
    )


def make_store() -> VectorStore:
    return VectorStore(QdrantClient(":memory:"), "test_indexing", 3)


def test_index_video_returns_result_and_stores_chunks() -> None:
    store = make_store()
    transcript = make_transcript()

    with (
        patch.object(indexing, "get_vector_store", return_value=store),
        patch.object(indexing, "get_embedder", return_value=FakeEmbedder()),
    ):
        result = indexing.index_video(transcript)

    assert result.indexed is True
    assert result.video_id == "vidA"
    assert result.title == "Test Video"
    assert result.segment_count == 10
    assert result.chunk_count > 0
    assert store.is_indexed("vidA") is True
    assert store.count_video("vidA") == result.chunk_count


def test_index_video_skips_when_already_indexed() -> None:
    store = make_store()
    transcript = make_transcript()

    with (
        patch.object(indexing, "get_vector_store", return_value=store),
        patch.object(indexing, "get_embedder", return_value=FakeEmbedder()),
    ):
        first = indexing.index_video(transcript)
        second = indexing.index_video(transcript)  # no force

    assert first.indexed is True
    assert second.indexed is False
    assert second.chunk_count == first.chunk_count


def test_index_video_force_reindexes() -> None:
    store = make_store()
    transcript = make_transcript()

    with (
        patch.object(indexing, "get_vector_store", return_value=store),
        patch.object(indexing, "get_embedder", return_value=FakeEmbedder()),
    ):
        indexing.index_video(transcript)
        forced = indexing.index_video(transcript, force=True)

    assert forced.indexed is True
    # Idempotent: same number of chunks after a forced re-index.
    assert store.count_video("vidA") == forced.chunk_count


def test_index_video_drops_empty_segments() -> None:
    store = make_store()
    transcript = make_transcript()
    transcript.segments.append(
        TranscriptSegment(text="[Music]", start=99.0, end=100.0, duration=1.0)
    )

    with (
        patch.object(indexing, "get_vector_store", return_value=store),
        patch.object(indexing, "get_embedder", return_value=FakeEmbedder()),
    ):
        result = indexing.index_video(transcript)

    # The [Music] segment was cleaned away, so it isn't counted.
    assert result.segment_count == 10


def test_index_status_helpers() -> None:
    store = make_store()
    transcript = make_transcript()

    with (
        patch.object(indexing, "get_vector_store", return_value=store),
        patch.object(indexing, "get_embedder", return_value=FakeEmbedder()),
    ):
        assert indexing.is_indexed("vidA") is False
        indexing.index_video(transcript)
        assert indexing.is_indexed("vidA") is True
        assert indexing.count_video("vidA") > 0
        indexing.delete_video("vidA")
        assert indexing.is_indexed("vidA") is False
