"""Tests for the Gemini-as-judge helper (SDK client faked, no network)."""

from __future__ import annotations

from backend.app.evaluation.judge import (
    JUDGE_SYSTEM,
    build_judge_prompt,
    judge_answer,
    parse_judge_response,
)
from backend.app.evaluation.models import EvalItem, RelevantWindow
from backend.app.exceptions import GeminiOverloadedError
from backend.app.models.chunk import ScoredChunk, TranscriptChunk

ITEM = EvalItem(
    id="judge-1",
    video_id="vidA",
    question="What does the chorus promise?",
    reference_answer="To never give you up.",
    relevant_windows=[RelevantWindow(start=15, end=40)],
)

HITS = [
    ScoredChunk(
        score=0.9,
        chunk=TranscriptChunk(
            chunk_id="vidA#1",
            video_id="vidA",
            chunk_index=1,
            text="Never gonna give you up, never gonna let you down",
            start=15,
            end=30,
            segment_start_idx=1,
            segment_end_idx=1,
        ),
    )
]


class FakeClient:
    def __init__(self, reply) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append({"prompt": prompt, "system": system})
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_parse_valid_json() -> None:
    score = parse_judge_response(
        '{"groundedness": 5, "relevance": 4, "faithfulness": 3, "reason": "solid"}'
    )
    assert score.groundedness == 5
    assert score.relevance == 4
    assert score.faithfulness == 3
    assert score.overall == 4.0
    assert score.reason == "solid"
    assert score.error is None


def test_parse_tolerates_code_fences_and_prose() -> None:
    raw = 'Here is the result:\n```json\n{"groundedness": 2, "relevance": 3, "faithfulness": 4}\n```'
    score = parse_judge_response(raw)
    assert score.groundedness == 2
    assert score.overall == 3.0


def test_parse_clamps_and_ignores_out_of_range() -> None:
    score = parse_judge_response(
        '{"groundedness": 9, "relevance": 4.6, "faithfulness": "bad"}'
    )
    assert score.groundedness is None
    assert score.relevance == 5  # rounded
    assert score.faithfulness is None
    assert score.overall == 5.0


def test_parse_without_json_reports_error() -> None:
    score = parse_judge_response("I cannot score this.")
    assert score.error is not None
    assert score.overall is None


def test_parse_invalid_json_reports_error() -> None:
    score = parse_judge_response('{"groundedness": }')
    assert score.error is not None


def test_build_judge_prompt_contains_question_answer_and_excerpts() -> None:
    prompt = build_judge_prompt(ITEM, "The chorus says never give you up [1].", HITS)
    assert "What does the chorus promise?" in prompt
    assert "To never give you up." in prompt
    assert "Never gonna give you up" in prompt
    assert "The chorus says never give you up [1]." in prompt


def test_judge_answer_uses_system_prompt_and_parses() -> None:
    client = FakeClient(
        '{"groundedness": 5, "relevance": 5, "faithfulness": 5, "reason": "ok"}'
    )

    score = judge_answer(client, ITEM, "An answer [1].", HITS)

    assert score.overall == 5.0
    assert client.calls[0]["system"] == JUDGE_SYSTEM
    assert "An answer [1]." in client.calls[0]["prompt"]


def test_judge_answer_records_typed_errors_instead_of_raising() -> None:
    client = FakeClient(GeminiOverloadedError("overloaded"))
    score = judge_answer(client, ITEM, "An answer.", HITS)
    assert score.error == "gemini_overloaded"
    assert score.overall is None


def test_judge_answer_records_unexpected_errors() -> None:
    client = FakeClient(RuntimeError("boom"))
    score = judge_answer(client, ITEM, "An answer.", HITS)
    assert score.error == "boom"
