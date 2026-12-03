"""API-level tests for Phase 1 endpoints (service layer mocked)."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.exceptions import InvalidVideoUrlError, TranscriptNotFoundError
from backend.app.main import app
from backend.app.models.transcript import TranscriptSegment, VideoMetadata, VideoTranscript

client = TestClient(app)


def test_health_returns_ok() -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "askTube"
    assert body["embedding_model"] == "all-MiniLM-L6-v2"
    # Whether a real key is configured depends on .env, so only assert the shape.
    assert isinstance(body["gemini_configured"], bool)


def test_extract_video_returns_timestamped_transcript() -> None:
    payload = VideoTranscript(
        video_id="dQw4w9WgXcQ",
        metadata=VideoMetadata(video_id="dQw4w9WgXcQ", title="Test Video"),
        language="English",
        language_code="en",
        is_generated=False,
        segment_count=1,
        duration=2.5,
        segments=[TranscriptSegment(text="Hello", start=0.0, end=2.5, duration=2.5)],
    )

    with patch(
        "backend.app.services.transcript.extract_video", return_value=payload
    ) as mocked:
        response = client.post(
            "/api/videos/extract",
            json={"video_url": "https://youtu.be/dQw4w9WgXcQ"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["video_id"] == "dQw4w9WgXcQ"
    assert body["metadata"]["watch_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert body["segments"][0]["start"] == 0.0
    assert body["segments"][0]["end"] == 2.5
    mocked.assert_awaited_once_with("https://youtu.be/dQw4w9WgXcQ", languages=None)


def test_extract_video_invalid_url_returns_400() -> None:
    with patch(
        "backend.app.services.transcript.extract_video",
        side_effect=InvalidVideoUrlError("bad url"),
    ):
        response = client.post(
            "/api/videos/extract", json={"video_url": "https://example.com/x"}
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_video_url"


def test_extract_video_missing_transcript_returns_404() -> None:
    with patch(
        "backend.app.services.transcript.extract_video",
        side_effect=TranscriptNotFoundError("no transcript"),
    ):
        response = client.post(
            "/api/videos/extract", json={"video_url": "https://youtu.be/dQw4w9WgXcQ"}
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "transcript_not_found"


def test_extract_video_requires_video_url() -> None:
    response = client.post("/api/videos/extract", json={})

    assert response.status_code == 422  # pydantic validation error
