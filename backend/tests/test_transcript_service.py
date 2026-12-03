"""Unit tests for the Module 1 transcript service (YouTube calls mocked)."""

from unittest.mock import patch

import pytest
from requests import HTTPError
from youtube_transcript_api import (
    FetchedTranscript,
    FetchedTranscriptSnippet,
    InvalidVideoId,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeRequestFailed,
)

from backend.app.exceptions import (
    InvalidVideoUrlError,
    TranscriptNotFoundError,
    VideoUnavailableError,
    YouTubeBlockedError,
    YouTubeFetchError,
)
from backend.app.services import transcript as transcript_service


class FakeTranscript:
    """Stand-in for youtube_transcript_api.Transcript."""

    def __init__(self, language_code, is_generated=False, fetched=None, error=None):
        self.language_code = language_code
        self.is_generated = is_generated
        self._fetched = fetched
        self._error = error

    def fetch(self, preserve_formatting=False):
        if self._error is not None:
            raise self._error
        return self._fetched


class FakeApi:
    """Stand-in for YouTubeTranscriptApi with a preset transcript list / error."""

    def __init__(self, transcript_list=None, error=None):
        self._transcript_list = transcript_list
        self._error = error

    def list(self, video_id):
        if self._error is not None:
            raise self._error
        return self._transcript_list


def make_fetched(snippets, language="English", language_code="en", is_generated=False):
    return FetchedTranscript(
        snippets=[
            FetchedTranscriptSnippet(text=text, start=start, duration=duration)
            for text, start, duration in snippets
        ],
        video_id="dQw4w9WgXcQ",
        language=language,
        language_code=language_code,
        is_generated=is_generated,
    )


async def test_fetch_transcript_builds_segments_with_timestamps() -> None:
    fetched = make_fetched(
        [("Hello world", 0.0, 2.5), ("  Second line  ", 2.5, 3.0), ("", 5.5, 1.0)]
    )
    fake = FakeApi([FakeTranscript("en", fetched=fetched)])

    with patch.object(transcript_service, "YouTubeTranscriptApi", lambda: fake):
        result = await transcript_service.fetch_transcript("dQw4w9WgXcQ")

    assert result.video_id == "dQw4w9WgXcQ"
    assert result.language_code == "en"
    assert result.is_generated is False
    assert result.segment_count == 2  # empty snippet dropped
    assert result.segments[0].start == 0.0
    assert result.segments[0].end == 2.5
    assert result.segments[0].duration == 2.5
    assert result.segments[1].text == "Second line"  # whitespace stripped
    assert result.segments[1].start == 2.5
    assert result.segments[1].end == 5.5
    assert result.duration == 5.5  # transcript span = last segment end


async def test_language_preference_picks_manual_before_generated() -> None:
    fetched_manual = make_fetched([("manual", 0.0, 1.0)], language_code="en")
    fetched_generated = make_fetched(
        [("generated", 0.0, 1.0)], language_code="en", is_generated=True
    )
    # Generated transcript listed first — selection must still prefer the manual one.
    fake = FakeApi(
        [
            FakeTranscript("en", fetched=fetched_generated, is_generated=True),
            FakeTranscript("en", fetched=fetched_manual),
        ]
    )

    with patch.object(transcript_service, "YouTubeTranscriptApi", lambda: fake):
        result = await transcript_service.fetch_transcript("dQw4w9WgXcQ")

    assert result.is_generated is False


async def test_explicit_languages_are_respected() -> None:
    fetched_en = make_fetched([("english", 0.0, 1.0)], language_code="en")
    fetched_hi = make_fetched(
        [("hindi", 0.0, 1.0)], language="Hindi", language_code="hi"
    )
    fake = FakeApi(
        [
            FakeTranscript("en", fetched=fetched_en),
            FakeTranscript("hi", fetched=fetched_hi),
        ]
    )

    with patch.object(transcript_service, "YouTubeTranscriptApi", lambda: fake):
        result = await transcript_service.fetch_transcript("dQw4w9WgXcQ", languages=["hi"])

    assert result.language_code == "hi"


async def test_no_matching_language_raises_transcript_not_found() -> None:
    fake = FakeApi(
        [FakeTranscript("de", fetched=make_fetched([("x", 0.0, 1.0)], language_code="de"))]
    )

    with patch.object(transcript_service, "YouTubeTranscriptApi", lambda: fake):
        with pytest.raises(TranscriptNotFoundError):
            await transcript_service.fetch_transcript("dQw4w9WgXcQ", languages=["en"])


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (TranscriptsDisabled("dQw4w9WgXcQ"), TranscriptNotFoundError),
        (VideoUnavailable("dQw4w9WgXcQ"), VideoUnavailableError),
        (InvalidVideoId("dQw4w9WgXcQ"), InvalidVideoUrlError),
        (RequestBlocked("dQw4w9WgXcQ"), YouTubeBlockedError),
        (YouTubeRequestFailed("dQw4w9WgXcQ", HTTPError("500")), YouTubeFetchError),
    ],
)
async def test_fetch_transcript_maps_youtube_errors(error, expected) -> None:
    fake = FakeApi(error=error)

    with patch.object(transcript_service, "YouTubeTranscriptApi", lambda: fake):
        with pytest.raises(expected):
            await transcript_service.fetch_transcript("dQw4w9WgXcQ")


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise HTTPError(f"status {self.status_code}")

    def json(self):
        return self._payload


class FakeAsyncClient:
    def __init__(self, response=None, error=None):
        self._response = response
        self._error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, params=None):
        if self._error is not None:
            raise self._error
        return self._response


async def test_fetch_metadata_parses_oembed() -> None:
    response = FakeResponse(
        payload={
            "title": "Test Video",
            "author_name": "Test Channel",
            "author_url": "https://www.youtube.com/@test",
            "thumbnail_url": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
        }
    )

    with patch.object(
        transcript_service.httpx, "AsyncClient", lambda **kwargs: FakeAsyncClient(response)
    ):
        metadata = await transcript_service.fetch_metadata("dQw4w9WgXcQ")

    assert metadata.video_id == "dQw4w9WgXcQ"
    assert metadata.title == "Test Video"
    assert metadata.author == "Test Channel"
    assert metadata.author_url == "https://www.youtube.com/@test"
    assert metadata.watch_url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


async def test_fetch_metadata_degrades_gracefully_on_error() -> None:
    with patch.object(
        transcript_service.httpx,
        "AsyncClient",
        lambda **kwargs: FakeAsyncClient(error=HTTPError("boom")),
    ):
        metadata = await transcript_service.fetch_metadata("dQw4w9WgXcQ")

    assert metadata.video_id == "dQw4w9WgXcQ"
    assert metadata.title is None
    assert metadata.watch_url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
