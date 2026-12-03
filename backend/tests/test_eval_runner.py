"""Tests for the evaluation runner (embedder, store and Gemini faked)."""

from __future__ import annotations

import pytest

from backend.app.evaluation.models import EvalItem, RelevantWindow
from backend.app.evaluation.runner import Deps, evaluate
from backend.app.exceptions import GeminiOverloadedError
from backend.app.models.chunk import ScoredChunk, TranscriptChunk

VIDEO_ID = "vidA"


def make_hit(index: int, start: float, end: float, score: float) -> ScoredChunk:
    return ScoredChunk(
        score=score,
        title="T",
        chunk=TranscriptChunk(
            chunk_id=f"{VIDEO_ID}#{index}",
            video_id=VIDEO_ID,
            chunk_index=index,
            text=f"chunk {index}",
            start=start,
            end=end,
            segment_start_idx=index,
            segment_end_idx=index,
        ),
    )


HITS = [
    make_hit(0, 0, 10, 0.5),
    make_hit(1, 15, 30, 0.9),
]


class FakeEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.1, 0.2]


class FakeStore:
    def __init__(self, hits: list[ScoredChunk]) -> None:
        self.hits = hits
        self.calls: list[dict] = []

    def search(self, video_id, query_vector, top_k=6, score_threshold=None):
        self.calls.append(
            {"video_id": video_id, "top_k": top_k, "score_threshold": score_threshold}
        )
        return self.hits[:top_k]


class FakeClient:
    model = "fake-model"

    def __init__(self, replies: list) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append({"prompt": prompt, "system": system})
        reply = self.replies.pop(0) if self.replies else "ok"
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_item(**overrides) -> EvalItem:
    base: dict = {
        "id": "i1",
        "video_id": VIDEO_ID,
        "question": "What does the chorus promise?",
        "keywords": ["never gonna give you up"],
        "relevant_windows": [RelevantWindow(start=15, end=40)],
    }
    base.update(overrides)
    return EvalItem(**base)


def make_deps(replies: list | None = None) -> tuple[Deps, FakeEmbedder, FakeStore, FakeClient]:
    embedder = FakeEmbedder()
    store = FakeStore(HITS)
    client = FakeClient(replies or [])
    return Deps(store=store, embedder=embedder, client=client), embedder, store, client


def test_retrieval_only_run_needs_no_client() -> None:
    embedder = FakeEmbedder()
    store = FakeStore(HITS)

    report = evaluate(
        [make_item()],
        modes=["transcript_grounded"],
        deps=Deps(store=store, embedder=embedder),
        retrieval_only=True,
    )

    assert report.retrieval_only is True
    assert report.judge_enabled is False
    assert len(report.reports) == 1
    mode_report = report.reports[0]
    assert mode_report.aggregate.recall_at_k == 1.0
    assert mode_report.aggregate.answered == 0
    assert mode_report.items[0].answer is None
    assert embedder.queries == ["What does the chorus promise?"]


def test_answer_run_produces_citations_and_metrics() -> None:
    deps, _embedder, store, client = make_deps(
        ["The chorus says [[2]] never gonna give you up."]
    )

    report = evaluate(
        [make_item()],
        modes=["transcript_grounded"],
        deps=deps,
        top_k=3,
    )

    mode_report = report.reports[0]
    item = mode_report.items[0]
    assert item.answer == "The chorus says [2] never gonna give you up."
    assert len(item.citations) == 1
    assert item.citations[0].chunk_id == f"{VIDEO_ID}#1"
    assert item.answer_metrics.keyword_recall == 1.0
    assert item.citation_metrics.citation_precision == 1.0
    assert item.citation_metrics.citation_recall == 1.0
    assert item.citation_metrics.timestamp_hit is True
    assert item.error is None
    assert mode_report.aggregate.answered == 1
    assert store.calls[0]["top_k"] == 3
    assert client.calls[0]["system"] is not None


def test_both_modes_are_evaluated_separately() -> None:
    deps, _embedder, _store, client = make_deps(
        ["grounded answer [[1]]", "deep answer [[1]]"]
    )

    report = evaluate(
        [make_item()],
        modes=["transcript_grounded", "contextual_deep_explanation"],
        deps=deps,
    )

    assert [r.mode for r in report.reports] == [
        "transcript_grounded",
        "contextual_deep_explanation",
    ]
    assert report.reports[0].items[0].answer == "grounded answer [1]"
    assert report.reports[1].items[0].answer == "deep answer [1]"
    assert len(client.calls) == 2


def test_answer_failure_is_recorded_but_retrieval_still_scores() -> None:
    deps, _embedder, _store, _client = make_deps(
        [GeminiOverloadedError("overloaded")]
    )

    report = evaluate(
        [make_item()],
        modes=["transcript_grounded"],
        deps=deps,
    )

    item = report.reports[0].items[0]
    assert item.error == "gemini_overloaded"
    assert item.answer is None
    assert item.retrieval.recall_at_k == 1.0
    assert report.reports[0].aggregate.answered == 0


def test_judge_scores_are_attached_when_enabled() -> None:
    deps, _embedder, _store, client = make_deps(
        [
            "The chorus says [[1]] never gonna give you up.",
            '{"groundedness": 5, "relevance": 4, "faithfulness": 5, "reason": "good"}',
        ]
    )

    report = evaluate(
        [make_item()],
        modes=["transcript_grounded"],
        deps=deps,
        use_judge=True,
    )

    item = report.reports[0].items[0]
    assert item.judge is not None
    assert item.judge.overall == 4.666666666666667
    assert report.judge_enabled is True
    assert report.reports[0].aggregate.judge_overall == 4.666666666666667
    assert len(client.calls) == 2


def test_threshold_override_reaches_the_store() -> None:
    deps, _embedder, store, _client = make_deps(["answer [[1]]"])

    evaluate(
        [make_item()],
        modes=["transcript_grounded"],
        deps=deps,
        threshold=0.3,
    )

    assert store.calls[0]["score_threshold"] == 0.3


def test_answer_run_requires_a_client() -> None:
    embedder = FakeEmbedder()
    store = FakeStore(HITS)

    with pytest.raises(ValueError, match="Gemini client"):
        evaluate(
            [make_item()],
            modes=["transcript_grounded"],
            deps=Deps(store=store, embedder=embedder),
        )
