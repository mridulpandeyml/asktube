"""API-level tests for Phase 2 ingest / index-status endpoints (services mocked)."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.chunk import IndexResult
from backend.app.models.transcript import TranscriptSegment, VideoMetadata, VideoTranscript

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


def test_ingest_indexes_video() -> None:
    result = IndexResult(
        video_id=VIDEO_ID,
        title="Test Video",
        segment_count=2,
        chunk_count=1,
        indexed=True,
    )

    with (
        patch(
            "backend.app.services.transcript.extract_video",
            return_value=make_transcript(),
        ) as mocked_extract,
        patch(
            "backend.app.services.indexing.index_video", return_value=result
        ) as mocked_index,
    ):
        response = client.post(
            "/api/videos/ingest", json={"video_url": f"https://youtu.be/{VIDEO_ID}"}
        )

    assert response.status_code == 200
    body = response.json()
    assert body["video_id"] == VIDEO_ID
    assert body["title"] == "Test Video"
    assert body["segment_count"] == 2
    assert body["chunk_count"] == 1
    assert body["indexed"] is True
    mocked_extract.assert_awaited_once()
    mocked_index.assert_called_once()
    assert mocked_index.call_args.kwargs["force"] is False


def test_ingest_passes_force_flag() -> None:
    result = IndexResult(
        video_id=VIDEO_ID, title="T", segment_count=2, chunk_count=1, indexed=True
    )

    with (
        patch(
            "backend.app.services.transcript.extract_video",
            return_value=make_transcript(),
        ),
        patch("backend.app.services.indexing.index_video", return_value=result) as mocked,
    ):
        response = client.post(
            "/api/videos/ingest",
            json={"video_url": f"https://youtu.be/{VIDEO_ID}", "force": True},
        )

    assert response.status_code == 200
    assert mocked.call_args.kwargs["force"] is True


def test_ingest_requires_video_url() -> None:
    response = client.post("/api/videos/ingest", json={})

    assert response.status_code == 422


def test_index_status_reports_indexed_video() -> None:
    with (
        patch("backend.app.services.indexing.is_indexed", return_value=True),
        patch("backend.app.services.indexing.count_video", return_value=5),
    ):
        response = client.get(f"/api/videos/{VIDEO_ID}/index")

    assert response.status_code == 200
    assert response.json() == {
        "video_id": VIDEO_ID,
        "indexed": True,
        "chunk_count": 5,
    }


def test_index_status_reports_unindexed_video() -> None:
    with (
        patch("backend.app.services.indexing.is_indexed", return_value=False),
        patch("backend.app.services.indexing.count_video", return_value=0),
    ):
        response = client.get(f"/api/videos/{VIDEO_ID}/index")

    assert response.status_code == 200
    assert response.json() == {
        "video_id": VIDEO_ID,
        "indexed": False,
        "chunk_count": 0,
    }


def test_ingest_transcript_indexes_client_segments() -> None:
    result = IndexResult(
        video_id=VIDEO_ID,
        title="Client Video",
        segment_count=2,
        chunk_count=1,
        indexed=True,
    )

    with patch("backend.app.services.indexing.index_video", return_value=result) as mocked:
        response = client.post(
            "/api/videos/ingest-transcript",
            json={
                "video_id": f"https://youtu.be/{VIDEO_ID}",
                "title": "Client Video",
                "language": "English",
                "language_code": "en",
                "is_generated": False,
                "segments": [
                    {"text": "hello", "start": 0.0, "end": 1.5, "duration": 1.5},
                    {"text": "world", "start": 1.5, "end": 3.0, "duration": 1.5},
                ],
            },
        )

    assert response.status_code == 200
    assert response.json()["indexed"] is True
    transcript_arg = mocked.call_args.args[0]
    assert transcript_arg.video_id == VIDEO_ID
    assert transcript_arg.metadata.title == "Client Video"
    assert transcript_arg.duration == 3.0
    assert len(transcript_arg.segments) == 2


def test_ingest_transcript_requires_non_empty_segments() -> None:
    response = client.post(
        "/api/videos/ingest-transcript",
        json={"video_id": VIDEO_ID, "segments": []},
    )

    assert response.status_code == 422
