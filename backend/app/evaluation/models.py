"""Schemas for Phase 7 evaluation: labeled items, scores and reports."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from ..models.chat import Citation


class RelevantWindow(BaseModel):
    """A time range (seconds) in the video that answers the question."""

    start: float = Field(..., ge=0, description="Start of the relevant range (seconds)")
    end: float = Field(..., ge=0, description="End of the relevant range (seconds)")

    @model_validator(mode="after")
    def _ordered(self) -> "RelevantWindow":
        if self.end < self.start:
            raise ValueError("relevant window end must be >= start")
        return self


class EvalItem(BaseModel):
    """One labeled question about one video.

    Ground truth can be given as relevant time windows (robust to chunking) or
    as explicit chunk IDs, plus keywords for a cheap answer check and an
    optional reference answer for the Gemini judge.
    """

    id: str = Field(..., min_length=1, description="Unique item ID")
    video_id: str = Field(..., min_length=1, description="YouTube ID or URL")
    question: str = Field(..., min_length=1)
    reference_answer: str | None = Field(
        None, description="Ideal answer, used by the judge and for humans"
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Phrases the answer should contain (case-insensitive)",
    )
    relevant_windows: list[RelevantWindow] = Field(
        default_factory=list, description="Time ranges that contain the answer"
    )
    relevant_chunk_ids: list[str] = Field(
        default_factory=list, description="Explicit relevant chunk IDs"
    )
    answerable: bool = Field(
        True, description="False = the transcript does not cover the question"
    )
    notes: str | None = None

    @model_validator(mode="after")
    def _has_some_label(self) -> "EvalItem":
        if self.answerable and not (
            self.relevant_windows
            or self.relevant_chunk_ids
            or self.keywords
            or self.reference_answer
        ):
            raise ValueError(
                f"item {self.id!r} is answerable but has no relevant windows, "
                "chunk IDs, keywords or reference answer"
            )
        return self


class RetrievedChunk(BaseModel):
    """One retrieved chunk as recorded in a report."""

    chunk_id: str
    start: float
    end: float
    score: float
    relevant: bool


class RetrievalScore(BaseModel):
    """Retrieval metrics for one item (None when no ground truth exists)."""

    recall_at_k: float | None = None
    mrr: float | None = None
    hit_at_k: float | None = None
    precision_at_k: float | None = None
    retrieved: list[RetrievedChunk] = Field(default_factory=list)


class CitationScore(BaseModel):
    """How well the answer's citations point at relevant transcript moments."""

    citation_count: int = 0
    citation_precision: float | None = None
    citation_recall: float | None = None
    timestamp_hit: bool | None = None
    unresolved_markers: int = 0


class AnswerScore(BaseModel):
    """Cheap lexical check of the answer against expected keywords."""

    keyword_recall: float | None = None
    keywords_matched: list[str] = Field(default_factory=list)
    keywords_missing: list[str] = Field(default_factory=list)


class JudgeScore(BaseModel):
    """Gemini-as-judge rubric scores (1-5); None fields when unavailable."""

    groundedness: int | None = None
    relevance: int | None = None
    faithfulness: int | None = None
    overall: float | None = None
    reason: str | None = None
    error: str | None = None


class ItemResult(BaseModel):
    """Everything measured for one item in one mode."""

    item_id: str
    video_id: str
    question: str
    mode: str
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    retrieval_query: str | None = None
    retrieval: RetrievalScore = Field(default_factory=RetrievalScore)
    citation_metrics: CitationScore = Field(default_factory=CitationScore)
    answer_metrics: AnswerScore = Field(default_factory=AnswerScore)
    judge: JudgeScore | None = None
    error: str | None = None


class AggregateMetrics(BaseModel):
    """Dataset-level averages (None = no item contributed that metric)."""

    items: int = 0
    answered: int = 0
    retrieval_items: int = 0
    recall_at_k: float | None = None
    mrr: float | None = None
    hit_at_k: float | None = None
    precision_at_k: float | None = None
    citation_precision: float | None = None
    citation_recall: float | None = None
    timestamp_hit_rate: float | None = None
    keyword_recall: float | None = None
    judge_groundedness: float | None = None
    judge_relevance: float | None = None
    judge_faithfulness: float | None = None
    judge_overall: float | None = None


class ModeReport(BaseModel):
    """One answer mode evaluated over the whole dataset."""

    mode: str
    top_k: int
    model: str
    aggregate: AggregateMetrics
    items: list[ItemResult] = Field(default_factory=list)


class EvalReport(BaseModel):
    """A full evaluation run (one or more modes)."""

    dataset: str
    created_at: str
    retrieval_only: bool
    judge_enabled: bool
    reports: list[ModeReport] = Field(default_factory=list)
