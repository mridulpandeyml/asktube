"""Module 3 & 4 endpoints: question answering (one-shot and chat)."""

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from ..models.chat import AskRequest, ChatRequest, ChatResponse
from ..services import indexing, qa, transcript as transcript_service

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    """Answer a question about an indexed video with timestamp citations.

    Modes: `transcript_grounded` (strictly from the transcript) and
    `contextual_deep_explanation` (transcript first, plus general knowledge).
    Pass prior turns in `history` to ask follow-up questions.
    """
    # Embedding, vector search and Gemini are all blocking -> off the event loop.
    return await run_in_threadpool(qa.answer_question, payload)


@router.post("/ask", response_model=ChatResponse)
async def ask(payload: AskRequest) -> ChatResponse:
    """One-shot: ingest the video if needed, then answer (same response as /chat).

    Skips extraction when the video is already indexed (unless `force` is true).
    """
    video_id = transcript_service.extract_video_id(payload.video_id)
    indexed = await run_in_threadpool(indexing.is_indexed, video_id)
    if payload.force or not indexed:
        transcript = await transcript_service.extract_video(
            payload.video_id, languages=payload.languages
        )
        await run_in_threadpool(
            indexing.index_video, transcript, force=payload.force
        )

    chat_payload = ChatRequest(
        video_id=video_id,
        question=payload.question,
        mode=payload.mode,
        history=payload.history,
        top_k=payload.top_k,
    )
    return await run_in_threadpool(qa.answer_question, chat_payload)
