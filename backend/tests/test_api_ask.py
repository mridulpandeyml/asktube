"""API-level tests for POST /api/ask (ingest-if-needed, then answer)."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.chat import ChatResponse
from backend.app.models.transcript import (
    TranscriptSegment,
    VideoMetadata,
    VideoTranscript,
)

client = TestClient(app)
VIDEO_ID = "dQw4w9WgXcQ"


def make_transcript() -> VideoTranscript:
    segments = [
        TranscriptSegment(text="hello there", start=0.0, end=1.0, duration=1.0),
        TranscriptSegment(text="general kenobi", start=1.0, end=2.0, duration=1.0),
    ]
    return VideoTranscript(
        video_id=VIDEO_ID,
        metadata=VideoMetadata(video_id=VIDEO_ID, title="Test Video"),
        language="English",
        language_code="en",
        is_generated=False,
        segment_count=len(segments),
        duration=2.0,
        segments=segments,
    )


def make_response() -> ChatResponse:
    return ChatResponse(
        video_id=VIDEO_ID,
        mode="transcript_grounded",
        question="Q?",
        answer="A [1].",
        citations=[],
        sources=[],
        model="gemini-3.8-flash",
        retrieval_query="Q?",
    )


def test_ask_ingests_then_answers_when_not_indexed() -> None:
    with (
        patch(
            "backend.app.services.indexing.is_indexed", return_value=False
        ) as mock_indexed,
        patch(
            "backend.app.services.transcript.extract_video",
            return_value=make_transcript(),
        ) as mock_extract,
        patch("backend.app.services.indexing.index_video") as mock_index,
        patch(
            "backend.app.services.qa.answer_question", return_value=make_response()
        ) as mock_answer,
    ):
        response = client.post(
            "/api/ask", json={"video_id": VIDEO_ID, "question": "Q?"}
        )

    assert response.status_code == 200
    mock_indexed.assert_called_once_with(VIDEO_ID)
    mock_extract.assert_awaited_once()
    mock_index.assert_called_once()
    assert mock_index.call_args.kwargs["force"] is False
    mock_answer.assert_called_once()
    assert mock_answer.call_args.args[0].video_id == VIDEO_ID


def test_ask_skips_ingest_when_already_indexed() -> None:
    with (
        patch("backend.app.services.indexing.is_indexed", return_value=True),
        patch("backend.app.services.transcript.extract_video") as mock_extract,
        patch("backend.app.services.indexing.index_video") as mock_index,
        patch(
            "backend.app.services.qa.answer_question", return_value=make_response()
        ),
    ):
        response = client.post(
            "/api/ask", json={"video_id": VIDEO_ID, "question": "Q?"}
        )

    assert response.status_code == 200
    mock_extract.assert_not_awaited()
    mock_index.assert_not_called()


def test_ask_force_reindexes_even_when_indexed() -> None:
    with (
        patch("backend.app.services.indexing.is_indexed", return_value=True),
        patch(
            "backend.app.services.transcript.extract_video",
            return_value=make_transcript(),
        ),
        patch("backend.app.services.indexing.index_video") as mock_index,
        patch(
            "backend.app.services.qa.answer_question", return_value=make_response()
        ),
    ):
        response = client.post(
            "/api/ask",
            json={"video_id": VIDEO_ID, "question": "Q?", "force": True},
        )

    assert response.status_code == 200
    mock_index.assert_called_once()
    assert mock_index.call_args.kwargs["force"] is True


def test_ask_normalizes_url_and_passes_languages() -> None:
    url = f"https://youtu.be/{VIDEO_ID}"
    with (
        patch(
            "backend.app.services.indexing.is_indexed", return_value=False
        ) as mock_indexed,
        patch(
            "backend.app.services.transcript.extract_video",
            return_value=make_transcript(),
        ) as mock_extract,
        patch("backend.app.services.indexing.index_video"),
        patch(
            "backend.app.services.qa.answer_question", return_value=make_response()
        ) as mock_answer,
    ):
        response = client.post(
            "/api/ask",
            json={"video_id": url, "question": "Q?", "languages": ["en"]},
        )

    assert response.status_code == 200
    mock_indexed.assert_called_once_with(VIDEO_ID)  # normalized
    mock_extract.assert_awaited_once_with(url, languages=["en"])
    assert mock_answer.call_args.args[0].video_id == VIDEO_ID


def test_ask_rejects_bad_video_id_before_any_work() -> None:
    with patch("backend.app.services.indexing.is_indexed") as mock_indexed:
        response = client.post(
            "/api/ask", json={"video_id": "nope", "question": "Q?"}
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_video_url"
    mock_indexed.assert_not_called()


def test_ask_requires_question_and_valid_mode() -> None:
    assert client.post("/api/ask", json={"video_id": VIDEO_ID}).status_code == 422
    assert (
        client.post(
            "/api/ask",
            json={"video_id": VIDEO_ID, "question": "Q?", "mode": "nope"},
        ).status_code
        == 422
    )
