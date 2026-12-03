"""Pydantic schemas for Module 3: chat/Q&A with timestamp citations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# The two answer modes from the project spec. Shared retrieval, different prompting.
ChatMode = Literal["transcript_grounded", "contextual_deep_explanation"]


class ChatMessage(BaseModel):
    """One prior conversation turn (oldest first) for follow-up questions."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    """Request body for POST /api/chat."""

    video_id: str = Field(
        ...,
        min_length=1,
        description="YouTube video ID or URL (normalized to a bare video ID)",
        examples=["dQw4w9WgXcQ"],
    )
    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Natural-language question about the video",
    )
    mode: ChatMode = Field(
        "transcript_grounded",
        description=(
            "transcript_grounded = answer strictly from the transcript; "
            "contextual_deep_explanation = transcript first, plus general knowledge"
        ),
    )
    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=20,
        description="Prior turns (oldest first) so follow-up questions make sense",
    )
    top_k: int | None = Field(
        None, ge=1, le=20, description="Override the configured retrieval top_k"
    )

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class Citation(BaseModel):
    """A single [[n]] reference in the answer, resolved to a timestamp link."""

    index: int = Field(..., description="Marker number in the answer (1-based)")
    chunk_id: str
    start: float = Field(..., description="Excerpt start (seconds)")
    end: float = Field(..., description="Excerpt end (seconds)")
    time_label: str = Field(..., description="Start time as mm:ss")
    url: str = Field(
        ..., description="Clickable link: https://youtu.be/<video_id>?t=<seconds>"
    )
    score: float = Field(..., description="Retrieval similarity score")
    snippet: str = Field(..., description="Short excerpt the citation points at")


class SourceChunk(BaseModel):
    """Every retrieved excerpt that was handed to the model as context."""

    index: int = Field(..., description="Position in the context block (1-based)")
    chunk_id: str
    start: float
    end: float
    time_label: str
    url: str
    score: float
    text: str


class ChatResponse(BaseModel):
    """Answer + resolved citations + the sources that produced it."""

    video_id: str
    mode: ChatMode
    question: str
    answer: str = Field(
        ..., description="Answer text with [[n]] markers converted to [n]"
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Only the excerpts actually referenced in the answer",
    )
    sources: list[SourceChunk] = Field(
        default_factory=list, description="All excerpts sent to the model"
    )
    model: str = Field(..., description="Gemini model that produced the answer")
    retrieval_query: str = Field(
        ...,
        description="Query used for retrieval (history-condensed on follow-ups)",
    )


class AskRequest(ChatRequest):
    """Request body for POST /api/ask (ingest-if-needed, then answer)."""

    languages: list[str] | None = Field(
        None,
        description=(
            "Preferred transcript language codes in priority order "
            "(used only when the video still needs ingesting)"
        ),
    )
    force: bool = Field(
        False,
        description="Re-index the video even if it is already indexed",
    )
