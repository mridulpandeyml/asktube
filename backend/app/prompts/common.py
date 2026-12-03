"""Shared prompt helpers: timestamps, history and transcript-context rendering."""

from __future__ import annotations

from typing import Sequence

from ..models.chat import ChatMessage
from ..models.chunk import ScoredChunk


def format_timestamp(seconds: float) -> str:
    """Format seconds as 'mm:ss' (or 'h:mm:ss' past an hour), like YouTube players."""
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def excerpt_url(video_id: str, start: float) -> str:
    """Clickable link that opens the video at the excerpt's start timestamp."""
    return f"https://youtu.be/{video_id}?t={max(0, int(round(start)))}"


def render_history(messages: Sequence[ChatMessage]) -> str:
    """Render prior turns as a prompt block ('' when there is no history)."""
    if not messages:
        return ""
    lines = ["Conversation so far:"]
    for message in messages:
        speaker = "User" if message.role == "user" else "Assistant"
        lines.append(f"{speaker}: {message.content}")
    return "\n".join(lines)


def render_context(hits: Sequence[ScoredChunk]) -> str:
    """Render retrieved chunks as numbered excerpts: '[n] (mm:ss-mm:ss)' + text.

    The numbering is what the model's [[n]] citation markers refer to.
    """
    blocks = []
    for index, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        window = f"{format_timestamp(chunk.start)}-{format_timestamp(chunk.end)}"
        blocks.append(f"[{index}] ({window})\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, context: str, history_block: str = "") -> str:
    """Assemble the user message: optional history, then excerpts, then the question."""
    sections = []
    if history_block:
        sections.append(history_block)
    sections.append(f"Transcript excerpts:\n\n{context}")
    sections.append(f"Question: {question}")
    return "\n\n".join(sections)
