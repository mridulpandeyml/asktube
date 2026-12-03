"""Unit tests for Module 2 transcript cleaning."""

from backend.app.models.transcript import TranscriptSegment
from backend.app.services.cleaning import clean_segments, clean_text


def test_removes_music_and_applause_markers() -> None:
    assert clean_text("[Music]") == ""
    assert clean_text("Hello [Applause] world") == "Hello world"
    assert clean_text("Laughter [Laughter] here") == "Laughter here"


def test_removes_music_note_characters() -> None:
    assert clean_text("♪♪♪") == ""
    assert clean_text("♪ We're no strangers ♪") == "We're no strangers"


def test_collapses_whitespace_and_newlines() -> None:
    assert clean_text("  spaced   out  ") == "spaced out"
    assert clean_text("line one\nline two") == "line one line two"


def test_fixes_space_before_punctuation() -> None:
    assert clean_text("Hello , world !") == "Hello, world!"
    assert clean_text("Wait ... really ?") == "Wait... really?"


def test_decodes_html_entities() -> None:
    assert clean_text("Tom &amp; Jerry") == "Tom & Jerry"
    assert clean_text("it&#39;s") == "it's"


def test_handles_non_breaking_space() -> None:
    assert clean_text("a\xa0b") == "a b"


def test_clean_segments_drops_empty_and_preserves_timestamps() -> None:
    segments = [
        TranscriptSegment(text="[Music]", start=0.0, end=2.0, duration=2.0),
        TranscriptSegment(text="  Hello  ", start=2.0, end=4.0, duration=2.0),
        TranscriptSegment(text="", start=4.0, end=5.0, duration=1.0),
    ]

    cleaned = clean_segments(segments)

    assert len(cleaned) == 1
    assert cleaned[0].text == "Hello"
    assert cleaned[0].start == 2.0
    assert cleaned[0].end == 4.0
    assert cleaned[0].duration == 2.0
