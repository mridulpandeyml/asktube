"""Unit tests for the Module 3 QA pipeline (embeddings, store and Gemini faked)."""

from __future__ import annotations

import pytest

from backend.app.config import get_settings
from backend.app.exceptions import (
    GeminiRequestError,
    InvalidVideoUrlError,
    VideoNotIndexedError,
)
from backend.app.models.chat import ChatMessage, ChatRequest, ChatResponse
from backend.app.models.chunk import ScoredChunk, TranscriptChunk
from backend.app.prompts import DEEP_EXPLANATION_SYSTEM, GROUNDED_SYSTEM
from backend.app.services import qa

VIDEO_ID = "dQw4w9WgXcQ"


def make_hit(index: int, start: float, end: float, text: str, score: float) -> ScoredChunk:
    return ScoredChunk(
        score=score,
        title="Test Video",
        chunk=TranscriptChunk(
            chunk_id=f"{VIDEO_ID}#{index}",
            video_id=VIDEO_ID,
            chunk_index=index,
            text=text,
            start=start,
            end=end,
            segment_start_idx=index,
            segment_end_idx=index,
        ),
    )


HITS = [
    make_hit(0, 0.0, 10.0, "We're no strangers to love", 0.62),
    make_hit(1, 195.3, 211.3, "Never gonna give you up", 0.66),
    make_hit(2, 12.0, 24.0, "You know the rules and so do I", 0.51),
]


class FakeEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.1] * 8


class FakeStore:
    def __init__(self, hits: list[ScoredChunk]) -> None:
        self.hits = hits
        self.calls: list[dict] = []

    def search(self, video_id, query_vector, top_k=6, score_threshold=None):
        self.calls.append(
            {
                "video_id": video_id,
                "top_k": top_k,
                "score_threshold": score_threshold,
            }
        )
        return self.hits


class FakeGemini:
    """Replays canned replies (or raises them) and records every call."""

    def __init__(self, replies: list) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append({"prompt": prompt, "system": system})
        reply = self.replies.pop(0) if self.replies else "ok"
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def env(monkeypatch):
    """Wire the QA pipeline to in-memory fakes; returns (embedder, store, gemini)."""
    embedder = FakeEmbedder()
    store = FakeStore(HITS)
    gemini = FakeGemini(["The chorus [[2]] says it all."])
    monkeypatch.setattr(qa, "get_embedder", lambda _name: embedder)
    monkeypatch.setattr(qa, "get_vector_store", lambda: store)
    monkeypatch.setattr(qa, "get_gemini_client", lambda: gemini)
    return embedder, store, gemini


def make_request(**overrides) -> ChatRequest:
    base: dict = {"video_id": VIDEO_ID, "question": "What does the chorus say?"}
    base.update(overrides)
    return ChatRequest(**base)


def test_answer_resolves_markers_into_timestamp_citations(env) -> None:
    embedder, store, gemini = env

    response = qa.answer_question(make_request())

    # Answer text: [[2]] -> [2], everything else untouched
    assert response.answer == "The chorus [2] says it all."
    assert response.video_id == VIDEO_ID
    assert response.mode == "transcript_grounded"
    assert response.retrieval_query == "What does the chorus say?"
    assert response.model == get_settings().gemini_model

    # The cited excerpt (index 2 -> HITS[1]) becomes a clickable link
    assert len(response.citations) == 1
    citation = response.citations[0]
    assert citation.index == 2
    assert citation.chunk_id == f"{VIDEO_ID}#1"
    assert citation.start == 195.3
    assert citation.time_label == "03:15"
    assert citation.url == f"https://youtu.be/{VIDEO_ID}?t=195"
    assert citation.snippet == "Never gonna give you up"

    # Sources carry every retrieved excerpt, numbered like the context block
    assert [source.index for source in response.sources] == [1, 2, 3]
    assert response.sources[1].url == f"https://youtu.be/{VIDEO_ID}?t=195"

    # Retrieval was video-scoped, used the question, and sent a system prompt
    assert store.calls[0]["video_id"] == VIDEO_ID
    assert embedder.queries == ["What does the chorus say?"]
    assert gemini.calls[0]["system"] == GROUNDED_SYSTEM
    assert "[1] (00:00-00:10)" in gemini.calls[0]["prompt"]


def test_mode_selects_the_deep_explanation_system_prompt(env) -> None:
    _embedder, _store, gemini = env

    response = qa.answer_question(
        make_request(mode="contextual_deep_explanation")
    )

    assert response.mode == "contextual_deep_explanation"
    assert gemini.calls[0]["system"] == DEEP_EXPLANATION_SYSTEM


def test_duplicate_and_out_of_order_markers_cite_once_in_appearance_order(env) -> None:
    _embedder, _store, gemini = env
    gemini.replies = ["Start with [[3]], then [[1]], then [[3]] again."]

    response = qa.answer_question(make_request())

    assert response.answer == "Start with [3], then [1], then [3] again."
    assert [citation.index for citation in response.citations] == [3, 1]


def test_unknown_marker_is_not_cited(env) -> None:
    _embedder, _store, gemini = env
    gemini.replies = ["See [[9]] for details."]

    response = qa.answer_question(make_request())

    assert response.citations == []
    assert "[9]" in response.answer  # left as plain text, not a broken link


def test_top_k_override_reaches_the_store(env) -> None:
    _embedder, store, _gemini = env

    qa.answer_question(make_request(top_k=2))

    assert store.calls[0]["top_k"] == 2


def test_video_without_index_raises_typed_error(env, monkeypatch) -> None:
    embedder, store, _gemini = env
    store.hits = []

    with pytest.raises(VideoNotIndexedError) as excinfo:
        qa.answer_question(make_request())

    assert excinfo.value.status_code == 404
    assert excinfo.value.code == "video_not_indexed"
    assert VIDEO_ID in (excinfo.value.detail or "")
    # the search really happened and came back empty for this video
    assert store.calls == [
        {"video_id": VIDEO_ID, "top_k": get_settings().top_k, "score_threshold": None}
    ]
    assert embedder.queries == ["What does the chorus say?"]


def test_unparsable_video_id_raises_typed_400(env) -> None:
    with pytest.raises(InvalidVideoUrlError):
        qa.answer_question(make_request(video_id="not a youtube url"))


def test_history_condenses_the_retrieval_query(env) -> None:
    embedder, store, gemini = env
    gemini.replies = [
        "never gonna give you up lyrics",  # condensed query
        "The chorus [[1]] spells it out.",  # final answer
    ]
    history = [
        ChatMessage(role="user", content="What does the chorus say?"),
        ChatMessage(role="assistant", content="It says it will never give you up."),
    ]

    response = qa.answer_question(
        make_request(question="and which lines exactly?", history=history)
    )

    # Retrieval used the condensed standalone query, not the raw follow-up
    assert response.retrieval_query == "never gonna give you up lyrics"
    assert embedder.queries == ["never gonna give you up lyrics"]
    assert store.calls[0]["video_id"] == VIDEO_ID

    # Two Gemini calls: condensation first, then the answer
    assert len(gemini.calls) == 2
    assert "Conversation so far:" in gemini.calls[0]["prompt"]
    assert "and which lines exactly?" in gemini.calls[0]["prompt"]
    # The answer call still sees the history inside the user prompt
    assert "Conversation so far:" in gemini.calls[1]["prompt"]
    assert response.answer == "The chorus [1] spells it out."


def test_condensation_failure_falls_back_to_the_raw_question(env) -> None:
    embedder, _store, gemini = env
    gemini.replies = [
        GeminiRequestError("condense failed"),
        "The answer [[1]].",
    ]
    history = [ChatMessage(role="user", content="previous question")]

    response = qa.answer_question(
        make_request(question="follow-up?", history=history)
    )

    assert response.retrieval_query == "follow-up?"
    assert embedder.queries == ["follow-up?"]
    assert response.answer == "The answer [1]."
