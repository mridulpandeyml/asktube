"""Pure metric functions for Phase 7 (no I/O, easy to test).

Relevance is defined by the labeled item: a chunk counts as relevant when its
ID is listed in ``relevant_chunk_ids`` or its time range overlaps any
``relevant_windows`` entry (within a tolerance, to absorb chunk boundaries).
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from ..models.chat import Citation
from ..models.chunk import ScoredChunk, TranscriptChunk
from .models import (
    AggregateMetrics,
    AnswerScore,
    CitationScore,
    EvalItem,
    ItemResult,
    RetrievalScore,
    RetrievedChunk,
)

MARKER_RE = re.compile(r"\[(\d+)\]")
RAW_MARKER_RE = re.compile(r"\[\[(\d+)\]\]")


def _overlaps(start: float, end: float, item: EvalItem, tolerance: float) -> bool:
    return any(
        start <= window.end + tolerance and end >= window.start - tolerance
        for window in item.relevant_windows
    )


def chunk_is_relevant(
    chunk: TranscriptChunk, item: EvalItem, tolerance: float = 0.0
) -> bool:
    """True when a chunk is labeled relevant for this item."""
    if item.relevant_chunk_ids and chunk.chunk_id in set(item.relevant_chunk_ids):
        return True
    return _overlaps(chunk.start, chunk.end, item, tolerance)


def citation_is_relevant(
    citation: Citation, item: EvalItem, tolerance: float = 0.0
) -> bool:
    """True when a cited excerpt is labeled relevant for this item."""
    if item.relevant_chunk_ids and citation.chunk_id in set(item.relevant_chunk_ids):
        return True
    return _overlaps(citation.start, citation.end, item, tolerance)


def _has_retrieval_ground_truth(item: EvalItem) -> bool:
    return item.answerable and bool(item.relevant_windows or item.relevant_chunk_ids)


def retrieval_metrics(
    hits: Sequence[ScoredChunk], item: EvalItem, k: int, tolerance: float = 0.0
) -> RetrievalScore:
    """Recall@k, MRR, hit@k and precision@k for one item.

    - recall@k: fraction of labeled relevant windows/chunk IDs covered by the hits
    - MRR: reciprocal rank of the first relevant hit (0 when none)
    - hit@k: 1 when at least one relevant chunk was retrieved
    - precision@k: fraction of retrieved chunks that are relevant
    """
    retrieved = [
        RetrievedChunk(
            chunk_id=hit.chunk.chunk_id,
            start=hit.chunk.start,
            end=hit.chunk.end,
            score=hit.score,
            relevant=chunk_is_relevant(hit.chunk, item, tolerance),
        )
        for hit in hits
    ]
    if not _has_retrieval_ground_truth(item):
        return RetrievalScore(retrieved=retrieved)

    relevant_flags = [entry.relevant for entry in retrieved]
    first_relevant = next(
        (rank for rank, flag in enumerate(relevant_flags, start=1) if flag), None
    )

    if item.relevant_chunk_ids:
        wanted = set(item.relevant_chunk_ids)
        found = len({entry.chunk_id for entry in retrieved if entry.chunk_id in wanted})
        total = len(wanted)
    else:
        covered = sum(
            1
            for window in item.relevant_windows
            if any(
                hit.chunk.start <= window.end + tolerance
                and hit.chunk.end >= window.start - tolerance
                for hit in hits
            )
        )
        found = covered
        total = len(item.relevant_windows)

    return RetrievalScore(
        recall_at_k=(found / total) if total else None,
        mrr=(1.0 / first_relevant) if first_relevant else 0.0,
        hit_at_k=1.0 if first_relevant else 0.0,
        precision_at_k=(
            sum(relevant_flags) / len(relevant_flags) if relevant_flags else None
        ),
        retrieved=retrieved,
    )


def citation_metrics(
    citations: Sequence[Citation],
    item: EvalItem,
    hits: Sequence[ScoredChunk],
    answer: str | None,
    tolerance: float = 0.0,
) -> CitationScore:
    """Citation precision/recall, timestamp hit and unresolved marker count."""
    unresolved = 0
    if answer:
        citation_indexes = {citation.index for citation in citations}
        # Raw [[n]] markers (unparsed output) count once, not also as [n].
        unresolved = len(RAW_MARKER_RE.findall(answer))
        cleaned = RAW_MARKER_RE.sub("", answer)
        unresolved += sum(
            1 for number in MARKER_RE.findall(cleaned) if int(number) not in citation_indexes
        )

    if not _has_retrieval_ground_truth(item):
        return CitationScore(
            citation_count=len(citations), unresolved_markers=unresolved
        )

    relevant_citations = [
        citation for citation in citations if citation_is_relevant(citation, item, tolerance)
    ]

    if item.relevant_chunk_ids:
        wanted = set(item.relevant_chunk_ids)
        cited = {citation.chunk_id for citation in citations}
        recall = len(wanted & cited) / len(wanted) if wanted else None
    else:
        covered = sum(
            1
            for window in item.relevant_windows
            if any(
                citation.start <= window.end + tolerance
                and citation.end >= window.start - tolerance
                for citation in citations
            )
        )
        recall = covered / len(item.relevant_windows) if item.relevant_windows else None

    return CitationScore(
        citation_count=len(citations),
        citation_precision=(
            len(relevant_citations) / len(citations) if citations else None
        ),
        citation_recall=recall,
        timestamp_hit=bool(relevant_citations),
        unresolved_markers=unresolved,
    )


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def keyword_recall(answer: str | None, keywords: Iterable[str]) -> AnswerScore:
    """Fraction of expected phrases present in the answer (case-insensitive)."""
    wanted = [keyword for keyword in keywords if keyword.strip()]
    if not wanted:
        return AnswerScore()
    if not answer:
        return AnswerScore(
            keyword_recall=0.0, keywords_missing=list(wanted)
        )

    haystack = _normalize(answer)
    matched = [keyword for keyword in wanted if _normalize(keyword) in haystack]
    missing = [keyword for keyword in wanted if keyword not in matched]
    return AnswerScore(
        keyword_recall=len(matched) / len(wanted),
        keywords_matched=matched,
        keywords_missing=missing,
    )


def _mean(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def aggregate(results: Sequence[ItemResult]) -> AggregateMetrics:
    """Dataset-level averages over all items that produced each metric."""
    retrieval = [result.retrieval for result in results]
    citations = [result.citation_metrics for result in results]
    answers = [result.answer_metrics for result in results]
    judges = [result.judge for result in results if result.judge is not None]

    return AggregateMetrics(
        items=len(results),
        answered=sum(1 for result in results if result.answer is not None),
        retrieval_items=sum(
            1 for score in retrieval if score.recall_at_k is not None
        ),
        recall_at_k=_mean(score.recall_at_k for score in retrieval),
        mrr=_mean(score.mrr for score in retrieval),
        hit_at_k=_mean(score.hit_at_k for score in retrieval),
        precision_at_k=_mean(score.precision_at_k for score in retrieval),
        citation_precision=_mean(score.citation_precision for score in citations),
        citation_recall=_mean(score.citation_recall for score in citations),
        timestamp_hit_rate=_mean(
            None if score.timestamp_hit is None else float(score.timestamp_hit)
            for score in citations
        ),
        keyword_recall=_mean(score.keyword_recall for score in answers),
        judge_groundedness=_mean(judge.groundedness for judge in judges),
        judge_relevance=_mean(judge.relevance for judge in judges),
        judge_faithfulness=_mean(judge.faithfulness for judge in judges),
        judge_overall=_mean(judge.overall for judge in judges),
    )


__all__ = [
    "aggregate",
    "chunk_is_relevant",
    "citation_is_relevant",
    "citation_metrics",
    "keyword_recall",
    "retrieval_metrics",
]
