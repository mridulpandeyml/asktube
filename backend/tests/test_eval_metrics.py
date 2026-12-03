"""Unit tests for Phase 7 metric functions (pure, no I/O)."""

from __future__ import annotations

from backend.app.evaluation.metrics import (
    aggregate,
    chunk_is_relevant,
    citation_metrics,
    keyword_recall,
    retrieval_metrics,
)
from backend.app.evaluation.models import (
    EvalItem,
    ItemResult,
    RelevantWindow,
    RetrievalScore,
)
from backend.app.models.chat import Citation
from backend.app.models.chunk import ScoredChunk, TranscriptChunk

VIDEO_ID = "vidA"


def make_chunk(index: int, start: float, end: float) -> TranscriptChunk:
    return TranscriptChunk(
        chunk_id=f"{VIDEO_ID}#{index}",
        video_id=VIDEO_ID,
        chunk_index=index,
        text=f"chunk {index}",
        start=start,
        end=end,
        segment_start_idx=index,
        segment_end_idx=index,
    )


def make_hit(chunk: TranscriptChunk, score: float) -> ScoredChunk:
    return ScoredChunk(score=score, chunk=chunk, title="T")


def make_item(**overrides) -> EvalItem:
    base: dict = {
        "id": "item-1",
        "video_id": VIDEO_ID,
        "question": "What happens?",
    }
    base.update(overrides)
    return EvalItem(**base)


def make_citation(index: int, chunk_id: str, start: float, end: float) -> Citation:
    return Citation(
        index=index,
        chunk_id=chunk_id,
        start=start,
        end=end,
        time_label="00:15",
        url="https://youtu.be/vidA?t=15",
        score=0.9,
        snippet="...",
    )


def test_window_overlap_defines_relevance() -> None:
    item = make_item(relevant_windows=[RelevantWindow(start=15, end=40)])

    assert chunk_is_relevant(make_chunk(0, 0, 10), item) is False
    assert chunk_is_relevant(make_chunk(1, 15, 30), item) is True
    assert chunk_is_relevant(make_chunk(2, 35, 50), item) is True  # partial overlap
    assert chunk_is_relevant(make_chunk(3, 40.5, 60), item, tolerance=1.0) is True
    assert chunk_is_relevant(make_chunk(3, 40.5, 60), item) is False


def test_chunk_id_ground_truth() -> None:
    item = make_item(relevant_chunk_ids=[f"{VIDEO_ID}#2"])
    assert chunk_is_relevant(make_chunk(2, 100, 120), item) is True
    assert chunk_is_relevant(make_chunk(0, 0, 10), item) is False


def test_retrieval_metrics_windows() -> None:
    item = make_item(relevant_windows=[RelevantWindow(start=15, end=40)])
    hits = [
        make_hit(make_chunk(0, 0, 10), 0.5),
        make_hit(make_chunk(1, 15, 30), 0.9),
        make_hit(make_chunk(2, 50, 60), 0.4),
    ]

    score = retrieval_metrics(hits, item, k=3)

    assert score.recall_at_k == 1.0
    assert score.mrr == 0.5  # first relevant at rank 2
    assert score.hit_at_k == 1.0
    assert score.precision_at_k == 1 / 3
    assert [entry.relevant for entry in score.retrieved] == [False, True, False]
    assert score.retrieved[1].chunk_id == f"{VIDEO_ID}#1"


def test_retrieval_metrics_missing_everything() -> None:
    item = make_item(relevant_windows=[RelevantWindow(start=15, end=40)])
    hits = [make_hit(make_chunk(0, 0, 10), 0.5)]

    score = retrieval_metrics(hits, item, k=3)

    assert score.recall_at_k == 0.0
    assert score.mrr == 0.0
    assert score.hit_at_k == 0.0
    assert score.precision_at_k == 0.0


def test_retrieval_metrics_partial_window_coverage() -> None:
    item = make_item(
        relevant_windows=[
            RelevantWindow(start=10, end=20),
            RelevantWindow(start=100, end=120),
        ]
    )
    hits = [make_hit(make_chunk(0, 10, 20), 0.8)]

    score = retrieval_metrics(hits, item, k=3)

    assert score.recall_at_k == 0.5
    assert score.mrr == 1.0


def test_retrieval_metrics_chunk_ids() -> None:
    item = make_item(relevant_chunk_ids=[f"{VIDEO_ID}#1", f"{VIDEO_ID}#5"])
    hits = [
        make_hit(make_chunk(1, 15, 30), 0.9),
        make_hit(make_chunk(2, 40, 50), 0.7),
    ]

    score = retrieval_metrics(hits, item, k=3)

    assert score.recall_at_k == 0.5  # 1 of 2 labeled chunk IDs found
    assert score.mrr == 1.0
    assert score.hit_at_k == 1.0


def test_retrieval_metrics_without_ground_truth_are_none() -> None:
    item = make_item(keywords=["hello"])
    hits = [make_hit(make_chunk(0, 0, 10), 0.5)]

    score = retrieval_metrics(hits, item, k=3)

    assert score.recall_at_k is None
    assert score.mrr is None
    assert score.hit_at_k is None
    assert score.precision_at_k is None
    assert score.retrieved[0].chunk_id == f"{VIDEO_ID}#0"


def test_unanswerable_items_skip_retrieval_metrics() -> None:
    item = make_item(answerable=False, reference_answer="not covered")
    score = retrieval_metrics([make_hit(make_chunk(0, 0, 10), 0.5)], item, k=3)
    assert score.recall_at_k is None
    assert score.mrr is None


def test_citation_precision_recall_and_hit() -> None:
    item = make_item(relevant_windows=[RelevantWindow(start=15, end=40)])
    hits = [make_hit(make_chunk(1, 15, 30), 0.9)]
    citations = [
        make_citation(1, f"{VIDEO_ID}#1", 15, 30),
        make_citation(2, f"{VIDEO_ID}#0", 0, 10),
    ]

    score = citation_metrics(citations, item, hits, "A [1] B [2]")

    assert score.citation_count == 2
    assert score.citation_precision == 0.5
    assert score.citation_recall == 1.0
    assert score.timestamp_hit is True
    assert score.unresolved_markers == 0


def test_citation_metrics_without_citations() -> None:
    item = make_item(relevant_windows=[RelevantWindow(start=15, end=40)])
    score = citation_metrics([], item, [], "No citations here.")
    assert score.citation_precision is None
    assert score.citation_recall == 0.0
    assert score.timestamp_hit is False


def test_unresolved_markers_counted_once() -> None:
    item = make_item(relevant_windows=[RelevantWindow(start=15, end=40)])
    citations = [make_citation(1, f"{VIDEO_ID}#1", 15, 30)]

    # [1] resolves, [9] does not, and one raw [[2]] marker
    score = citation_metrics(citations, item, [], "See [1], [9] and [[2]].")

    assert score.unresolved_markers == 2


def test_keyword_recall_is_case_insensitive() -> None:
    score = keyword_recall(
        "Never gonna GIVE you up, never gonna let you down",
        ["never gonna give you up", "never gonna let you down", "never gonna run around"],
    )
    assert score.keyword_recall == 2 / 3
    assert score.keywords_matched == [
        "never gonna give you up",
        "never gonna let you down",
    ]
    assert score.keywords_missing == ["never gonna run around"]


def test_keyword_recall_without_answer_or_keywords() -> None:
    assert keyword_recall(None, ["x"]).keyword_recall == 0.0
    assert keyword_recall("anything", []).keyword_recall is None


def test_aggregate_averages_and_skips_none() -> None:
    results = [
        ItemResult(
            item_id="a",
            video_id=VIDEO_ID,
            question="q",
            mode="transcript_grounded",
            answer="answer a",
            retrieval=RetrievalScore(recall_at_k=1.0, mrr=1.0, hit_at_k=1.0),
        ),
        ItemResult(
            item_id="b",
            video_id=VIDEO_ID,
            question="q",
            mode="transcript_grounded",
            answer=None,
            retrieval=RetrievalScore(recall_at_k=0.0, mrr=0.0, hit_at_k=0.0),
        ),
        ItemResult(
            item_id="c",
            video_id=VIDEO_ID,
            question="q",
            mode="transcript_grounded",
            retrieval=RetrievalScore(),  # no ground truth -> all None
        ),
    ]

    agg = aggregate(results)

    assert agg.items == 3
    assert agg.answered == 1
    assert agg.retrieval_items == 2
    assert agg.recall_at_k == 0.5
    assert agg.mrr == 0.5
    assert agg.hit_at_k == 0.5
    assert agg.keyword_recall is None
