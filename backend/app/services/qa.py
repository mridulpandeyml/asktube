"""Module 3: retrieval-augmented QA over one video's transcript, with citations.

Flow: validate video ID -> (condense follow-up) -> embed query -> video-scoped
search -> build numbered context -> Gemini -> resolve [[n]] markers into
timestamp citations.
"""

from __future__ import annotations

import logging
import re

from ..config import get_settings
from ..exceptions import AskTubeError, VideoNotIndexedError
from ..models.chat import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Citation,
    SourceChunk,
)
from ..models.chunk import ScoredChunk
from ..prompts import (
    build_prompt,
    excerpt_url,
    format_timestamp,
    render_context,
    render_history,
)
from ..services.gemini_client import get_gemini_client
from ..services.transcript import extract_video_id
from .embeddings import get_embedder
from .vector_store import get_vector_store

logger = logging.getLogger(__name__)

# The model cites excerpts as [[2]]; we resolve them to clickable [2] + a link.
MARKER_PATTERN = re.compile(r"\[\[(\d+)\]\]")
SNIPPET_CHARS = 160
CONDENSE_SYSTEM = "You rewrite follow-up questions into standalone search queries."


def _snippet(text: str) -> str:
    """Collapse whitespace and truncate an excerpt for the citation payload."""
    flat = " ".join(text.split())
    return flat if len(flat) <= SNIPPET_CHARS else flat[: SNIPPET_CHARS - 1] + "…"


def _condense_query(question: str, history: list[ChatMessage], client) -> str:
    """Rewrite a follow-up into a standalone retrieval query (best effort).

    Falls back to the raw question if condensation fails - retrieval still works,
    it just cannot resolve pronouns like "it" or "that part".
    """
    history_block = render_history(history)
    prompt = (
        f"{history_block}\n\n"
        f"New question: {question}\n\n"
        "Rewrite the new question as one standalone semantic search query for a "
        "video transcript, resolving references such as 'it', 'that part' or "
        "'the second point' from the conversation. "
        "Output only the query - no quotes, no commentary."
    )
    try:
        text = client.generate(prompt, system=CONDENSE_SYSTEM).strip().strip("\"'")
    except AskTubeError as exc:
        logger.warning(
            "Query condensation failed (%s); retrieving with the raw question", exc.code
        )
        return question
    return text or question


def parse_answer(
    raw: str, hits: list[ScoredChunk], video_id: str
) -> tuple[str, list[Citation]]:
    """Convert ``[[n]]`` markers to ``[n]`` and resolve them into citations.

    Invalid or unknown marker numbers stay as plain ``[n]`` text and are not
    cited; repeated markers are cited once, in order of first appearance.
    """
    resolved: dict[int, Citation] = {}
    order: list[int] = []

    def _replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if 1 <= index <= len(hits) and index not in resolved:
            hit = hits[index - 1]
            chunk = hit.chunk
            resolved[index] = Citation(
                index=index,
                chunk_id=chunk.chunk_id,
                start=chunk.start,
                end=chunk.end,
                time_label=format_timestamp(chunk.start),
                url=excerpt_url(video_id, chunk.start),
                score=round(hit.score, 4),
                snippet=_snippet(chunk.text),
            )
            order.append(index)
        return f"[{index}]"

    answer = MARKER_PATTERN.sub(_replace, raw)
    return answer, [resolved[index] for index in order]


def _source_chunks(hits: list[ScoredChunk], video_id: str) -> list[SourceChunk]:
    return [
        SourceChunk(
            index=index,
            chunk_id=hit.chunk.chunk_id,
            start=hit.chunk.start,
            end=hit.chunk.end,
            time_label=format_timestamp(hit.chunk.start),
            url=excerpt_url(video_id, hit.chunk.start),
            score=round(hit.score, 4),
            text=hit.chunk.text,
        )
        for index, hit in enumerate(hits, start=1)
    ]


def answer_question(payload: ChatRequest) -> ChatResponse:
    """Synchronous QA pipeline (the endpoint runs it in a threadpool).

    Raises:
        InvalidVideoUrlError: the video_id/URL cannot be parsed.
        GeminiNotConfiguredError: GEMINI_API_KEY is still the placeholder.
        VideoNotIndexedError: nothing indexed for this video to retrieve.
        GeminiRequestError: the Gemini call failed or returned nothing.
    """
    settings = get_settings()

    # Typed 400 first, then typed 503 (fail fast before loading the embedder).
    video_id = extract_video_id(payload.video_id)
    client = get_gemini_client()

    # Follow-ups: condense history + question into a standalone search query.
    retrieval_query = payload.question
    if payload.history:
        retrieval_query = _condense_query(payload.question, payload.history, client)

    top_k = payload.top_k or settings.top_k
    embedder = get_embedder(settings.embedding_model)
    hits = get_vector_store().search(
        video_id,
        embedder.embed_query(retrieval_query),
        top_k=top_k,
        score_threshold=settings.retrieval_score_threshold,
    )
    if not hits:
        raise VideoNotIndexedError(
            "No indexed transcript found for this video",
            detail=f"video_id={video_id}; ingest it first via POST /api/videos/ingest",
        )

    system_prompt, user_prompt = build_prompt(
        payload.mode, payload.question, render_context(hits), payload.history
    )
    raw = client.generate(user_prompt, system=system_prompt)
    answer, citations = parse_answer(raw, hits, video_id)

    return ChatResponse(
        video_id=video_id,
        mode=payload.mode,
        question=payload.question,
        answer=answer,
        citations=citations,
        sources=_source_chunks(hits, video_id),
        model=settings.gemini_model,
        retrieval_query=retrieval_query,
    )


__all__ = [
    "answer_question",
    "parse_answer",
]
