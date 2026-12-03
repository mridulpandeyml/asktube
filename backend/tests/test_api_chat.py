"""API-level tests for POST /api/chat (the QA service is mocked)."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app.exceptions import (
    GeminiNotConfiguredError,
    InvalidVideoUrlError,
    VideoNotIndexedError,
)
from backend.app.main import app
from backend.app.models.chat import ChatResponse

client = TestClient(app)
VIDEO_ID = "dQw4w9WgXcQ"


def make_response() -> ChatResponse:
    return ChatResponse(
        video_id=VIDEO_ID,
        mode="transcript_grounded",
        question="What does the chorus say?",
        answer="The chorus [2] says it all.",
        citations=[
            {
                "index": 2,
                "chunk_id": f"{VIDEO_ID}#1",
                "start": 195.3,
                "end": 211.3,
                "time_label": "03:15",
                "url": f"https://youtu.be/{VIDEO_ID}?t=195",
                "score": 0.657,
                "snippet": "Never gonna give you up",
            }
        ],
        sources=[
            {
                "index": 1,
                "chunk_id": f"{VIDEO_ID}#0",
                "start": 0.0,
                "end": 10.0,
                "time_label": "00:00",
                "url": f"https://youtu.be/{VIDEO_ID}?t=0",
                "score": 0.62,
                "text": "We're no strangers to love",
            }
        ],
        model="gemini-3.8-flash",
        retrieval_query="What does the chorus say?",
    )


def test_chat_returns_answer_with_citations() -> None:
    with patch(
        "backend.app.services.qa.answer_question", return_value=make_response()
    ) as mocked:
        response = client.post(
            "/api/chat",
            json={"video_id": VIDEO_ID, "question": "What does the chorus say?"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["video_id"] == VIDEO_ID
    assert body["mode"] == "transcript_grounded"
    assert body["answer"] == "The chorus [2] says it all."
    assert body["citations"][0]["url"] == f"https://youtu.be/{VIDEO_ID}?t=195"
    assert body["citations"][0]["time_label"] == "03:15"
    assert body["sources"][0]["index"] == 1
    assert body["model"] == "gemini-3.8-flash"
    assert body["retrieval_query"] == "What does the chorus say?"
    mocked.assert_called_once()
    request = mocked.call_args.args[0]
    assert request.video_id == VIDEO_ID
    assert request.mode == "transcript_grounded"
    assert request.history == []


def test_chat_passes_mode_history_and_top_k() -> None:
    payload = {
        "video_id": f"https://youtu.be/{VIDEO_ID}",
        "question": "and the second point?",
        "mode": "contextual_deep_explanation",
        "history": [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
        ],
        "top_k": 3,
    }

    with patch(
        "backend.app.services.qa.answer_question", return_value=make_response()
    ) as mocked:
        response = client.post("/api/chat", json=payload)

    assert response.status_code == 200
    request = mocked.call_args.args[0]
    assert request.video_id == f"https://youtu.be/{VIDEO_ID}"
    assert request.mode == "contextual_deep_explanation"
    assert len(request.history) == 2
    assert request.top_k == 3


def test_chat_video_not_indexed_is_404() -> None:
    with patch(
        "backend.app.services.qa.answer_question",
        side_effect=VideoNotIndexedError(
            "No indexed transcript found for this video",
            detail=f"video_id={VIDEO_ID}",
        ),
    ):
        response = client.post(
            "/api/chat", json={"video_id": VIDEO_ID, "question": "Q?"}
        )

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "video_not_indexed"
    assert VIDEO_ID in error["detail"]


def test_chat_without_gemini_key_is_503() -> None:
    with patch(
        "backend.app.services.qa.answer_question",
        side_effect=GeminiNotConfiguredError("GEMINI_API_KEY is not configured"),
    ):
        response = client.post(
            "/api/chat", json={"video_id": VIDEO_ID, "question": "Q?"}
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "gemini_not_configured"


def test_chat_with_bad_video_url_is_400() -> None:
    with patch(
        "backend.app.services.qa.answer_question",
        side_effect=InvalidVideoUrlError("Not a YouTube URL"),
    ):
        response = client.post("/api/chat", json={"video_id": "nope", "question": "Q?"})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_video_url"


def test_chat_requires_video_id_and_question() -> None:
    assert client.post("/api/chat", json={"question": "Q?"}).status_code == 422
    assert client.post("/api/chat", json={"video_id": VIDEO_ID}).status_code == 422


def test_chat_rejects_blank_question_and_unknown_mode() -> None:
    blank = client.post(
        "/api/chat", json={"video_id": VIDEO_ID, "question": "   "}
    )
    assert blank.status_code == 422

    bad_mode = client.post(
        "/api/chat",
        json={"video_id": VIDEO_ID, "question": "Q?", "mode": "creative_writing"},
    )
    assert bad_mode.status_code == 422


def test_chat_rejects_bad_history_roles() -> None:
    response = client.post(
        "/api/chat",
        json={
            "video_id": VIDEO_ID,
            "question": "Q?",
            "history": [{"role": "system", "content": "hi"}],
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize("mode", ["transcript_grounded", "contextual_deep_explanation"])
def test_chat_accepts_both_modes(mode: str) -> None:
    with patch(
        "backend.app.services.qa.answer_question", return_value=make_response()
    ):
        response = client.post(
            "/api/chat",
            json={"video_id": VIDEO_ID, "question": "Q?", "mode": mode},
        )

    assert response.status_code == 200
