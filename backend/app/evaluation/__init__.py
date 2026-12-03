"""Phase 7: offline evaluation of retrieval, citations, grounding and answers."""

from __future__ import annotations

from .dataset import items_by_video, load_dataset
from .judge import build_judge_prompt, judge_answer, parse_judge_response
from .metrics import (
    aggregate,
    citation_metrics,
    keyword_recall,
    retrieval_metrics,
)
from .models import (
    AggregateMetrics,
    AnswerScore,
    CitationScore,
    EvalItem,
    EvalReport,
    ItemResult,
    JudgeScore,
    ModeReport,
    RelevantWindow,
    RetrievalScore,
)
from .report import render_markdown, write_report
from .runner import Deps, evaluate, evaluate_items

__all__ = [
    "AggregateMetrics",
    "AnswerScore",
    "CitationScore",
    "Deps",
    "EvalItem",
    "EvalReport",
    "ItemResult",
    "JudgeScore",
    "ModeReport",
    "RelevantWindow",
    "RetrievalScore",
    "aggregate",
    "build_judge_prompt",
    "citation_metrics",
    "evaluate",
    "evaluate_items",
    "items_by_video",
    "judge_answer",
    "keyword_recall",
    "load_dataset",
    "parse_judge_response",
    "render_markdown",
    "retrieval_metrics",
    "write_report",
]
