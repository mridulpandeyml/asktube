"""Module 3 prompts: two answer modes sharing one retrieval/context format."""

from __future__ import annotations

from typing import Sequence

from ..models.chat import ChatMessage, ChatMode
from .common import (
    build_user_prompt,
    excerpt_url,
    format_timestamp,
    render_context,
    render_history,
)
from .deep_explanation import DEEP_EXPLANATION_SYSTEM
from .grounded import GROUNDED_SYSTEM

SYSTEM_PROMPTS: dict[str, str] = {
    "transcript_grounded": GROUNDED_SYSTEM,
    "contextual_deep_explanation": DEEP_EXPLANATION_SYSTEM,
}

__all__ = [
    "DEEP_EXPLANATION_SYSTEM",
    "GROUNDED_SYSTEM",
    "SYSTEM_PROMPTS",
    "build_prompt",
    "build_user_prompt",
    "excerpt_url",
    "format_timestamp",
    "render_context",
    "render_history",
]


def build_prompt(
    mode: ChatMode | str,
    question: str,
    context: str,
    history: Sequence[ChatMessage] = (),
) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for the requested answer mode.

    Unknown modes fall back to the transcript-grounded system prompt.
    """
    system = SYSTEM_PROMPTS.get(mode, GROUNDED_SYSTEM)
    user_prompt = build_user_prompt(question, context, render_history(history))
    return system, user_prompt
