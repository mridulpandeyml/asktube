"""Unit tests for Module 3 prompt templates and context rendering."""

from backend.app.models.chat import ChatMessage
from backend.app.models.chunk import ScoredChunk, TranscriptChunk
from backend.app.prompts import (
    DEEP_EXPLANATION_SYSTEM,
    GROUNDED_SYSTEM,
    build_prompt,
    excerpt_url,
    format_timestamp,
    render_context,
    render_history,
)

VIDEO_ID = "dQw4w9WgXcQ"


def make_hit(
    index: int, start: float, end: float, text: str, score: float = 0.5
) -> ScoredChunk:
    return ScoredChunk(
        score=score,
        title="Test Video",
        chunk=TranscriptChunk(
            chunk_id=f"{VIDEO_ID}#{index}",
            video_id=VIDEO_ID,
            chunk_index=index,
            text=text,
            start=start,
            end=end,
            segment_start_idx=index,
            segment_end_idx=index,
        ),
    )


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65.4) == "01:05"
    assert format_timestamp(195.3) == "03:15"
    assert format_timestamp(211.3) == "03:31"
    assert format_timestamp(3725) == "1:02:05"  # past an hour -> h:mm:ss
    assert format_timestamp(-3) == "00:00"  # never negative


def test_excerpt_url_links_to_the_start_timestamp() -> None:
    assert excerpt_url(VIDEO_ID, 195.3) == f"https://youtu.be/{VIDEO_ID}?t=195"
    assert excerpt_url(VIDEO_ID, 0) == f"https://youtu.be/{VIDEO_ID}?t=0"


def test_render_context_numbers_excerpts_with_time_windows() -> None:
    hits = [
        make_hit(0, 0.0, 10.0, "first excerpt"),
        make_hit(1, 195.3, 211.3, "second excerpt"),
    ]

    context = render_context(hits)

    assert "[1] (00:00-00:10)\nfirst excerpt" in context
    assert "[2] (03:15-03:31)\nsecond excerpt" in context
    assert "\n\n" in context  # blocks separated by a blank line


def test_render_history_is_empty_without_messages() -> None:
    assert render_history([]) == ""


def test_render_history_renders_both_roles_in_order() -> None:
    messages = [
        ChatMessage(role="user", content="What is the chorus?"),
        ChatMessage(role="assistant", content="The chorus is about never letting go."),
    ]

    block = render_history(messages)

    assert block.startswith("Conversation so far:")
    assert "User: What is the chorus?" in block
    assert "Assistant: The chorus is about never letting go." in block
    assert block.index("User:") < block.index("Assistant:")


def test_build_prompt_grounded_uses_its_system_and_context() -> None:
    system, user = build_prompt(
        "transcript_grounded",
        "What is the chorus about?",
        "[1] (03:15-03:31)\nNever gonna give you up",
    )

    assert system == GROUNDED_SYSTEM
    assert "[[n]]" in system  # citation marker contract is documented
    assert "What is the chorus about?" in user
    assert "[1] (03:15-03:31)" in user
    assert "Conversation so far:" not in user  # no history -> no history block


def test_build_prompt_deep_explanation_uses_a_different_system() -> None:
    system, _ = build_prompt("contextual_deep_explanation", "Why?", "ctx")

    assert system == DEEP_EXPLANATION_SYSTEM
    assert system != GROUNDED_SYSTEM


def test_build_prompt_places_history_before_excerpts() -> None:
    history = [ChatMessage(role="user", content="and the second point?")]

    _, user = build_prompt(
        "transcript_grounded", "and the second point?", "[1] (00:00-01:00)\ntext", history
    )

    assert "Conversation so far:" in user
    assert user.index("Conversation so far:") < user.index("Transcript excerpts:")
    assert user.endswith("Question: and the second point?")


def test_build_prompt_unknown_mode_falls_back_to_grounded() -> None:
    system, _ = build_prompt("something_else", "Q", "ctx")

    assert system == GROUNDED_SYSTEM
