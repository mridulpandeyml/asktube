"""Tests for the in-memory chunk-size sweep."""

from __future__ import annotations

from backend.app.evaluation.chunking_sweep import sweep_chunking
from backend.app.evaluation.models import EvalItem, RelevantWindow
from backend.app.models.transcript import (
    TranscriptSegment,
    VideoMetadata,
    VideoTranscript,
)

VIDEO_ID = "vidA"


def make_transcript() -> VideoTranscript:
    segments = [
        TranscriptSegment(text="hello there general kenobi", start=0, end=5, duration=5),
        TranscriptSegment(
            text="never gonna give you up never gonna let you down",
            start=15,
            end=25,
            duration=10,
        ),
        TranscriptSegment(
            text="filler text about something else entirely",
            start=30,
            end=40,
            duration=10,
        ),
    ]
    return VideoTranscript(
        video_id=VIDEO_ID,
        metadata=VideoMetadata(video_id=VIDEO_ID, title="Test Video"),
        language="English",
        language_code="en",
        is_generated=False,
        segment_count=len(segments),
        duration=40.0,
        segments=segments,
    )


class KeywordEmbedder:
    """Vector = [1,0,0] for 'never' text, [0,1,0] otherwise (normalized)."""

    def embed_texts(self, texts):
        return [
            [1.0, 0.0, 0.0] if "never" in text else [0.0, 1.0, 0.0]
            for text in texts
        ]

    def embed_query(self, query):
        return [1.0, 0.0, 0.0] if "never" in query else [0.0, 1.0, 0.0]


def make_item(video_id: str = VIDEO_ID, question: str = "never gonna give you up?") -> EvalItem:
    return EvalItem(
        id="item-1",
        video_id=video_id,
        question=question,
        relevant_windows=[RelevantWindow(start=15, end=25)],
    )


def test_sweep_returns_one_result_per_chunk_size() -> None:
    results = sweep_chunking(
        make_transcript(),
        [make_item()],
        KeywordEmbedder(),
        sizes=[400, 800],
        top_k=3,
    )

    assert [result.chunk_size for result in results] == [400, 800]
    for result in results:
        assert result.items == 1
        assert result.chunk_count >= 1
        assert result.recall_at_k == 1.0
        assert result.hit_at_k == 1.0
        assert result.mrr == 1.0


def test_sweep_ignores_items_for_other_videos() -> None:
    results = sweep_chunking(
        make_transcript(),
        [make_item(video_id="vidB")],
        KeywordEmbedder(),
        sizes=[400],
        top_k=3,
    )

    assert results[0].items == 0
    assert results[0].recall_at_k is None
    assert results[0].mrr is None


def test_sweep_skips_unanswerable_items() -> None:
    item = EvalItem(
        id="u1",
        video_id=VIDEO_ID,
        question="never gonna give you up?",
        answerable=False,
        reference_answer="not covered",
    )
    results = sweep_chunking(
        make_transcript(), [item], KeywordEmbedder(), sizes=[400], top_k=3
    )
    assert results[0].items == 0
    assert results[0].recall_at_k is None


def test_overlap_defaults_to_fifteen_percent() -> None:
    results = sweep_chunking(
        make_transcript(), [make_item()], KeywordEmbedder(), sizes=[1000], top_k=3
    )
    assert results[0].overlap == 150
