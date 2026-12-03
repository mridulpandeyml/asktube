"""Typed application errors that map cleanly onto HTTP responses."""

from __future__ import annotations


class AskTubeError(Exception):
    """Base class for all askTube application errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


class InvalidVideoUrlError(AskTubeError):
    """The provided value could not be parsed as a YouTube URL / video ID."""

    status_code = 400
    code = "invalid_video_url"


class VideoUnavailableError(AskTubeError):
    """The video exists but cannot be accessed (deleted, private, unplayable...)."""

    status_code = 404
    code = "video_unavailable"


class TranscriptNotFoundError(AskTubeError):
    """No usable transcript exists for the video."""

    status_code = 404
    code = "transcript_not_found"


class YouTubeFetchError(AskTubeError):
    """Unexpected upstream failure while talking to YouTube."""

    status_code = 502
    code = "youtube_fetch_failed"


class YouTubeBlockedError(AskTubeError):
    """YouTube is blocking / rate-limiting requests from this IP."""

    status_code = 503
    code = "youtube_blocked"


class VideoNotIndexedError(AskTubeError):
    """The video has no indexed transcript chunks to retrieve from."""

    status_code = 404
    code = "video_not_indexed"


class GeminiNotConfiguredError(AskTubeError):
    """GEMINI_API_KEY is missing or still the placeholder value."""

    status_code = 503
    code = "gemini_not_configured"


class GeminiRequestError(AskTubeError):
    """The Google Gemini API call failed or returned no usable text."""

    status_code = 502
    code = "gemini_request_failed"


class GeminiOverloadedError(AskTubeError):
    """Gemini is rate-limiting or temporarily overloaded (transient capacity)."""

    status_code = 503
    code = "gemini_overloaded"
