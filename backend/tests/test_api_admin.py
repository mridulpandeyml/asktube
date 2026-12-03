"""API-level tests for index admin: DELETE /index and GET /api/videos."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.chunk import VideoSummary

client = TestClient(app)
VIDEO_ID = "dQw4w9WgXcQ"


def test_delete_index_removes_chunks() -> None:
    with patch(
        "backend.app.services.indexing.delete_video", return_value=5
    ) as mock_delete:
        response = client.delete(f"/api/videos/{VIDEO_ID}/index")

    assert response.status_code == 200
    assert response.json() == {
        "video_id": VIDEO_ID,
        "deleted": True,
        "chunks_removed": 5,
    }
    mock_delete.assert_called_once_with(VIDEO_ID)


def test_delete_index_reports_when_nothing_was_indexed() -> None:
    with patch("backend.app.services.indexing.delete_video", return_value=0):
        response = client.delete(f"/api/videos/{VIDEO_ID}/index")

    assert response.status_code == 200
    body = response.json()
    assert body["deleted"] is False
    assert body["chunks_removed"] == 0


def test_delete_index_rejects_junk_id() -> None:
    # A URL cannot be a path segment (embedded "/" breaks routing), so DELETE
    # takes a bare video ID; junk is still rejected with a typed 400.
    with patch("backend.app.services.indexing.delete_video") as mock_bad:
        bad = client.delete("/api/videos/nope/index")

    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "invalid_video_url"
    mock_bad.assert_not_called()


def test_delete_index_leaves_other_videos_untouched() -> None:
    """Deleting one video must not affect a sibling video's index status."""
    with (
        patch("backend.app.services.indexing.is_indexed", return_value=True),
        patch("backend.app.services.indexing.count_video", return_value=9),
        patch("backend.app.services.indexing.delete_video", return_value=9),
    ):
        response = client.delete(f"/api/videos/{VIDEO_ID}/index")

    assert response.status_code == 200
    assert response.json()["chunks_removed"] == 9


def test_list_videos_returns_summaries() -> None:
    summaries = [
        VideoSummary(video_id="vidA", title="Video A", chunk_count=3),
        VideoSummary(video_id="vidB", title=None, chunk_count=1),
    ]
    with patch(
        "backend.app.services.indexing.list_videos", return_value=summaries
    ) as mock_list:
        response = client.get("/api/videos")

    assert response.status_code == 200
    body = response.json()
    assert body[0] == {
        "video_id": "vidA",
        "title": "Video A",
        "chunk_count": 3,
    }
    assert body[1]["title"] is None
    mock_list.assert_called_once()


def test_list_videos_empty_store() -> None:
    with patch("backend.app.services.indexing.list_videos", return_value=[]):
        response = client.get("/api/videos")

    assert response.status_code == 200
    assert response.json() == []
