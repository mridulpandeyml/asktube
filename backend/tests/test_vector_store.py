"""Integration tests for the Qdrant vector store (in-memory Qdrant, no server)."""

import pytest
from qdrant_client import QdrantClient

from backend.app.models.chunk import TranscriptChunk
from backend.app.services.vector_store import VectorStore

VECTOR_SIZE = 4


@pytest.fixture()
def store() -> VectorStore:
    client = QdrantClient(":memory:")
    return VectorStore(client, "test_chunks", VECTOR_SIZE)


def make_chunks(video_id: str, count: int) -> list[TranscriptChunk]:
    return [
        TranscriptChunk(
            chunk_id=f"{video_id}#{i}",
            video_id=video_id,
            chunk_index=i,
            text=f"chunk {i} of {video_id}",
            start=float(i),
            end=float(i + 1),
            segment_start_idx=i,
            segment_end_idx=i,
        )
        for i in range(count)
    ]


def test_index_and_count(store: VectorStore) -> None:
    chunks = make_chunks("vidA", 3)
    vectors = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]

    assert store.is_indexed("vidA") is False
    assert store.count_video("vidA") == 0

    written = store.index_video("vidA", "Video A", chunks, vectors)

    assert written == 3
    assert store.is_indexed("vidA") is True
    assert store.count_video("vidA") == 3


def test_reindex_is_idempotent(store: VectorStore) -> None:
    store.index_video("vidA", "Video A", make_chunks("vidA", 4), [[1, 0, 0, 0]] * 4)
    # Re-index with fewer chunks: old points must be replaced, not duplicated.
    store.index_video("vidA", "Video A", make_chunks("vidA", 2), [[1, 0, 0, 0]] * 2)

    assert store.count_video("vidA") == 2


def test_search_is_restricted_to_video(store: VectorStore) -> None:
    store.index_video("vidA", "Video A", make_chunks("vidA", 3), [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    store.index_video("vidB", "Video B", make_chunks("vidB", 2), [[0, 0, 0, 1], [1, 1, 0, 0]])

    results = store.search("vidA", query_vector=[1.0, 0.0, 0.0, 0.0], top_k=10)

    assert results
    assert all(r.chunk.video_id == "vidA" for r in results)
    assert len(results) == 3  # only vidA's chunks


def test_search_ranks_by_score(store: VectorStore) -> None:
    store.index_video(
        "vidA",
        "Video A",
        make_chunks("vidA", 3),
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    )

    results = store.search("vidA", query_vector=[0.0, 1.0, 0.0, 0.0], top_k=3)

    assert results[0].chunk.chunk_index == 1  # exact vector match first
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[0].title == "Video A"
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_returns_payload_fields(store: VectorStore) -> None:
    store.index_video("vidA", "Video A", make_chunks("vidA", 1), [[1.0, 0.0, 0.0, 0.0]])

    result = store.search("vidA", query_vector=[1.0, 0.0, 0.0, 0.0], top_k=1)[0]

    chunk = result.chunk
    assert chunk.chunk_id == "vidA#0"
    assert chunk.text == "chunk 0 of vidA"
    assert chunk.start == 0.0
    assert chunk.end == 1.0
    assert chunk.segment_start_idx == 0
    assert chunk.segment_end_idx == 0


def test_delete_video(store: VectorStore) -> None:
    store.index_video("vidA", "Video A", make_chunks("vidA", 3), [[1, 0, 0, 0]] * 3)

    store.delete_video("vidA")

    assert store.is_indexed("vidA") is False
    assert store.count_video("vidA") == 0


def test_search_on_missing_collection_returns_empty(store: VectorStore) -> None:
    assert store.search("vidA", query_vector=[1.0, 0, 0, 0]) == []
    assert store.count_video("vidA") == 0


def test_index_video_rejects_misaligned_chunks_and_vectors(store: VectorStore) -> None:
    with pytest.raises(ValueError):
        store.index_video("vidA", "A", make_chunks("vidA", 2), [[1, 0, 0, 0]])
