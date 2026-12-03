"""Unit tests for Module 2 chunking (size, overlap, timestamps)."""

from backend.app.models.transcript import TranscriptSegment
from backend.app.services.chunking import chunk_segments


def make_segments(count: int, text_len: int = 40) -> list[TranscriptSegment]:
    """`count` segments, each ~`text_len` chars, 1s apart, starting at t=0."""
    text = "word " * (text_len // 5)  # ~text_len chars
    return [
        TranscriptSegment(
            text=text.strip(),
            start=float(i),
            end=float(i + 1),
            duration=1.0,
        )
        for i in range(count)
    ]


def test_empty_input_gives_no_chunks() -> None:
    assert chunk_segments([], "vid") == []


def test_chunks_respect_size_budget() -> None:
    segments = make_segments(50, text_len=40)  # 50 * ~40 = 2000 chars
    chunks = chunk_segments(segments, "vid", chunk_size=200, overlap=40)

    assert len(chunks) > 1
    # Each chunk stays within budget (a single oversized segment would exceed it).
    for chunk in chunks:
        assert len(chunk.text) <= 200


def test_overlap_between_consecutive_chunks() -> None:
    segments = make_segments(50, text_len=40)
    chunks = chunk_segments(segments, "vid", chunk_size=200, overlap=40)

    # Overlap => next chunk starts at or before previous chunk's last segment.
    for previous, current in zip(chunks, chunks[1:]):
        assert current.segment_start_idx <= previous.segment_end_idx


def test_timestamps_match_first_and_last_segment() -> None:
    segments = make_segments(50, text_len=40)
    chunks = chunk_segments(segments, "vid", chunk_size=200, overlap=40)

    for chunk in chunks:
        assert chunk.start == segments[chunk.segment_start_idx].start
        assert chunk.end == segments[chunk.segment_end_idx].end


def test_segment_indices_are_contiguous_and_progress() -> None:
    segments = make_segments(50, text_len=40)
    chunks = chunk_segments(segments, "vid", chunk_size=200, overlap=40)

    for chunk in chunks:
        assert chunk.segment_start_idx <= chunk.segment_end_idx
    for previous, current in zip(chunks, chunks[1:]):
        # Progress is guaranteed (no infinite loop / no stuck window).
        assert current.segment_start_idx > previous.segment_start_idx
        # End index never moves backwards (overlap can repeat the last segment).
        assert current.segment_end_idx >= previous.segment_end_idx


def test_chunk_ids_are_stable_and_sequential() -> None:
    segments = make_segments(50, text_len=40)
    chunks = chunk_segments(segments, "vid", chunk_size=200, overlap=40)

    assert [c.chunk_id for c in chunks] == [f"vid#{i}" for i in range(len(chunks))]
    assert all(c.video_id == "vid" for c in chunks)


def test_single_oversized_segment_becomes_one_chunk() -> None:
    segments = [
        TranscriptSegment(text="x" * 500, start=0.0, end=1.0, duration=1.0),
        TranscriptSegment(text="y" * 10, start=1.0, end=2.0, duration=1.0),
    ]
    chunks = chunk_segments(segments, "vid", chunk_size=100, overlap=20)

    # First segment alone exceeds the budget but is still emitted as one chunk.
    assert chunks[0].text.startswith("xxx")
    assert chunks[0].segment_start_idx == 0
    assert chunks[0].segment_end_idx == 0
