"""Module 2: transcript cleaning and normalization."""

from __future__ import annotations

import html
import re

from ..models.transcript import TranscriptSegment

# Bracketed caption markers such as [Music], [Applause], [Laughter], [BLANK_AUDIO]
_MARKER_BRACKETS = re.compile(r"\[\s*[A-Za-z\s♪♫•\-_]*\s*\]")
# Standalone musical-note characters that YouTube captions sprinkle in
_MUSIC_NOTES = re.compile(r"[♪♫]")
# Non-breaking / exotic whitespace
_WHITESPACE = re.compile(r"\s+")
# Space before punctuation: "Hello , world !" -> "Hello, world!"
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")


def clean_text(text: str) -> str:
    """Normalize one caption snippet: markers out, whitespace collapsed."""
    if not text:
        return ""

    cleaned = html.unescape(text)          # &amp; -> &, &#39; -> '
    cleaned = cleaned.replace("\xa0", " ")  # non-breaking space
    cleaned = _MUSIC_NOTES.sub("", cleaned)
    cleaned = _MARKER_BRACKETS.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT.sub(r"\1", cleaned)
    cleaned = _WHITESPACE.sub(" ", cleaned)
    return cleaned.strip()


def clean_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Clean every segment's text, dropping empty ones. Timestamps are preserved."""
    cleaned: list[TranscriptSegment] = []
    for segment in segments:
        text = clean_text(segment.text)
        if not text:
            continue
        cleaned.append(
            TranscriptSegment(
                text=text,
                start=segment.start,
                end=segment.end,
                duration=segment.duration,
            )
        )
    return cleaned
