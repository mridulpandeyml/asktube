"""Module 1: YouTube video + transcript extraction.

Responsibilities:
- Parse a video ID from a URL or a bare ID.
- Fetch best-effort video metadata (title, author, thumbnail) via YouTube oEmbed.
- Fetch the timestamped transcript, preserving segment start/end times.
- Translate youtube-transcript-api errors into typed askTube errors.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Sequence
from urllib.parse import parse_qs, urlparse

import httpx
from fastapi.concurrency import run_in_threadpool
from youtube_transcript_api import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    FailedToCreateConsentCookie,
    FetchedTranscript,
    InvalidVideoId,
    IpBlocked,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeDataUnparsable,
    YouTubeRequestFailed,
    YouTubeTranscriptApi,
)

from ..exceptions import (
    AskTubeError,
    InvalidVideoUrlError,
    TranscriptNotFoundError,
    VideoUnavailableError,
    YouTubeBlockedError,
    YouTubeFetchError,
)
from ..models.transcript import TranscriptSegment, VideoMetadata, VideoTranscript

logger = logging.getLogger(__name__)

OEMBED_URL = "https://www.youtube.com/oembed"
WATCH_URL_TEMPLATE = "https://www.youtube.com/watch?v={video_id}"
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
METADATA_TIMEOUT_SECONDS = 10.0
DEFAULT_LANGUAGE_PREFERENCE = ["en"]
YOUTUBE_HOSTS = {"youtube.com", "youtu.be", "youtube-nocookie.com"}
URL_PATH_PREFIXES = {"shorts", "embed", "live", "v"}


def extract_video_id(value: str) -> str:
    """Extract an 11-character YouTube video ID from a URL or a bare ID.

    Accepts watch URLs, youtu.be links, /shorts/, /embed/, /live/, /v/ links,
    scheme-less URLs, m./www./music. subdomains and bare video IDs.
    """
    if value is None:
        raise InvalidVideoUrlError("A YouTube video URL or ID is required")

    candidate = value.strip()
    if not candidate:
        raise InvalidVideoUrlError("A YouTube video URL or ID is required")

    if VIDEO_ID_PATTERN.match(candidate):
        return candidate

    parsed = urlparse(candidate if "://" in candidate else f"https://{candidate}")
    host = (parsed.hostname or "").lower()
    host = host.removeprefix("www.").removeprefix("m.").removeprefix("music.")
    if host not in YOUTUBE_HOSTS:
        raise InvalidVideoUrlError(f"Not a YouTube URL: {value!r}")

    video_id = ""
    if host == "youtu.be":
        video_id = parsed.path.lstrip("/").split("/")[0]
    else:
        parts = [part for part in parsed.path.split("/") if part]
        if parts and parts[0] == "watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif parts and parts[0] in URL_PATH_PREFIXES and len(parts) > 1:
            video_id = parts[1]

    if VIDEO_ID_PATTERN.match(video_id):
        return video_id
    raise InvalidVideoUrlError(f"Could not parse a YouTube video ID from: {value!r}")


def _select_transcript(transcript_list, languages: Sequence[str] | None):
    """Pick the best transcript: preferred languages first, manual before generated."""
    manual = [t for t in transcript_list if not t.is_generated]
    generated = [t for t in transcript_list if t.is_generated]

    def _match(group, language_code: str):
        for transcript in group:
            code = transcript.language_code
            if code == language_code or code.startswith(f"{language_code}-"):
                return transcript
        return None

    if languages:
        for language_code in languages:
            for group in (manual, generated):
                found = _match(group, language_code)
                if found is not None:
                    return found
    else:
        for language_code in DEFAULT_LANGUAGE_PREFERENCE:
            for group in (manual, generated):
                found = _match(group, language_code)
                if found is not None:
                    return found
        for group in (manual, generated):
            if group:
                return group[0]

    available = sorted({t.language_code for t in transcript_list})
    raise TranscriptNotFoundError(
        "No transcript is available for this video",
        detail=f"available_languages={available or 'none'}",
    )


def _fetch_transcript_sync(video_id: str, languages: Sequence[str] | None) -> FetchedTranscript:
    # A fresh client per call: YouTubeTranscriptApi is not thread-safe (holds a requests.Session).
    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)
    transcript = _select_transcript(transcript_list, languages)
    return transcript.fetch()


def _map_youtube_error(exc: Exception, video_id: str) -> AskTubeError:
    """Translate youtube-transcript-api exceptions into typed askTube errors."""
    if isinstance(exc, TranscriptsDisabled):
        return TranscriptNotFoundError(
            "Transcripts are disabled for this video", detail=f"video_id={video_id}"
        )
    if isinstance(exc, VideoUnavailable):
        return VideoUnavailableError(
            "This video is no longer available", detail=f"video_id={video_id}"
        )
    if isinstance(exc, VideoUnplayable):
        return VideoUnavailableError(
            "This video cannot be played, so its transcript cannot be retrieved",
            detail=str(exc),
        )
    if isinstance(exc, AgeRestricted):
        return VideoUnavailableError(
            "This video is age-restricted and its transcript cannot be retrieved",
            detail=f"video_id={video_id}",
        )
    if isinstance(exc, InvalidVideoId):
        return InvalidVideoUrlError(
            "YouTube rejected this video ID as invalid", detail=f"video_id={video_id}"
        )
    if isinstance(exc, (RequestBlocked, IpBlocked)):
        return YouTubeBlockedError(
            "YouTube is blocking requests from this IP address", detail=str(exc)
        )
    if isinstance(exc, PoTokenRequired):
        return YouTubeBlockedError(
            "YouTube requires additional authentication (PO token) for this video",
            detail=str(exc),
        )
    if isinstance(exc, (YouTubeRequestFailed, YouTubeDataUnparsable, FailedToCreateConsentCookie)):
        return YouTubeFetchError("Failed to fetch the transcript from YouTube", detail=str(exc))
    if isinstance(exc, CouldNotRetrieveTranscript):
        return YouTubeFetchError("Could not retrieve a transcript from YouTube", detail=str(exc))
    return YouTubeFetchError("Unexpected error while fetching the transcript", detail=repr(exc))


def _to_video_transcript(
    video_id: str, fetched: FetchedTranscript, metadata: VideoMetadata | None = None
) -> VideoTranscript:
    segments = [
        TranscriptSegment(
            text=snippet.text.strip(),
            start=round(snippet.start, 3),
            end=round(snippet.start + snippet.duration, 3),
            duration=round(snippet.duration, 3),
        )
        for snippet in fetched.snippets
        if snippet.text.strip()
    ]
    if not segments:
        raise TranscriptNotFoundError(
            "The transcript for this video is empty", detail=f"video_id={video_id}"
        )

    return VideoTranscript(
        video_id=video_id,
        metadata=metadata or VideoMetadata(video_id=video_id),
        language=fetched.language,
        language_code=fetched.language_code,
        is_generated=fetched.is_generated,
        segment_count=len(segments),
        duration=round(segments[-1].end, 3),
        segments=segments,
    )


async def fetch_transcript(
    video_id: str, languages: Sequence[str] | None = None
) -> VideoTranscript:
    """Fetch the timestamped transcript for a video (async; blocking I/O runs in a thread)."""
    try:
        fetched = await run_in_threadpool(_fetch_transcript_sync, video_id, languages)
    except AskTubeError:
        raise
    except Exception as exc:  # noqa: BLE001 - mapped into typed errors below
        raise _map_youtube_error(exc, video_id) from exc
    return _to_video_transcript(video_id, fetched)


async def fetch_metadata(video_id: str) -> VideoMetadata:
    """Fetch video metadata via YouTube oEmbed (best-effort; never raises)."""
    params = {"url": WATCH_URL_TEMPLATE.format(video_id=video_id), "format": "json"}
    try:
        async with httpx.AsyncClient(
            timeout=METADATA_TIMEOUT_SECONDS, follow_redirects=True
        ) as client:
            response = await client.get(OEMBED_URL, params=params)
            response.raise_for_status()
            data = response.json()
    except Exception as exc:  # noqa: BLE001 - metadata is best-effort by design
        logger.warning("Metadata lookup failed for %s: %s", video_id, exc)
        return VideoMetadata(video_id=video_id)

    return VideoMetadata(
        video_id=video_id,
        title=data.get("title"),
        author=data.get("author_name"),
        author_url=data.get("author_url"),
        thumbnail_url=data.get("thumbnail_url"),
    )


async def extract_video(
    video_url: str, languages: Sequence[str] | None = None
) -> VideoTranscript:
    """Module 1 end-to-end: parse video ID, then fetch metadata + transcript concurrently."""
    video_id = extract_video_id(video_url)
    transcript, metadata = await asyncio.gather(
        fetch_transcript(video_id, languages),
        fetch_metadata(video_id),
    )
    transcript.metadata = metadata
    return transcript
