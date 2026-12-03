"""Run an evaluation dataset through the real retrieval + answer pipeline.

Dependencies are injectable (``Deps``) so tests can fake the embedder, vector
store and Gemini client, while the CLI uses the cached production services.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

from ..config import get_settings
from ..exceptions import AskTubeError
from ..models.chat import ChatMode
from ..models.chunk import ScoredChunk
from ..prompts import build_prompt, render_context
from ..services.qa import parse_answer
from .judge import judge_answer
from .metrics import aggregate, citation_metrics, keyword_recall, retrieval_metrics
from .models import EvalItem, EvalReport, ItemResult, ModeReport

logger = logging.getLogger(__name__)


@dataclass
class Deps:
    """Injectable dependencies for an evaluation run."""

    store: Any
    embedder: Any
    client: Any | None = None


def default_deps(*, retrieval_only: bool = False) -> Deps:
    """Production dependencies (heavy imports are deferred until called)."""
    from ..services.embeddings import get_embedder
    from ..services.gemini_client import get_gemini_client
    from ..services.vector_store import get_vector_store

    settings = get_settings()
    return Deps(
        store=get_vector_store(),
        embedder=get_embedder(settings.embedding_model),
        client=None if retrieval_only else get_gemini_client(),
    )


def retrieve(
    item: EvalItem,
    deps: Deps,
    *,
    top_k: int,
    threshold: float | None,
) -> list[ScoredChunk]:
    """Video-scoped semantic search for one item's question."""
    vector = deps.embedder.embed_query(item.question)
    return deps.store.search(
        item.video_id, vector, top_k=top_k, score_threshold=threshold
    )


def evaluate_items(
    items: Sequence[EvalItem],
    *,
    mode: ChatMode | str,
    top_k: int,
    threshold: float | None,
    deps: Deps,
    retrieval_only: bool = False,
    use_judge: bool = False,
    tolerance: float = 0.0,
) -> ModeReport:
    """Evaluate every item in one mode and aggregate the metrics."""
    if not retrieval_only and deps.client is None:
        raise ValueError("answer generation requires a Gemini client in Deps")

    settings = get_settings()
    results: list[ItemResult] = []

    for item in items:
        hits = retrieve(item, deps, top_k=top_k, threshold=threshold)
        result = ItemResult(
            item_id=item.id,
            video_id=item.video_id,
            question=item.question,
            mode=str(mode),
            retrieval_query=item.question,
            retrieval=retrieval_metrics(hits, item, top_k, tolerance),
        )

        if not retrieval_only and deps.client is not None:
            try:
                system, user = build_prompt(
                    mode, item.question, render_context(hits)
                )
                raw = deps.client.generate(user, system=system)
                answer, citations = parse_answer(raw, hits, item.video_id)
                result.answer = answer
                result.citations = citations
                result.answer_metrics = keyword_recall(answer, item.keywords)
                result.citation_metrics = citation_metrics(
                    citations, item, hits, answer, tolerance
                )
                if use_judge:
                    result.judge = judge_answer(deps.client, item, answer, hits)
            except AskTubeError as exc:
                # One failed answer must not abort the whole run.
                logger.warning("Answer failed for %s: %s", item.id, exc.code)
                result.error = exc.code

        results.append(result)

    model = getattr(deps.client, "model", None) or settings.gemini_model
    return ModeReport(
        mode=str(mode),
        top_k=top_k,
        model=model,
        aggregate=aggregate(results),
        items=results,
    )


def evaluate(
    items: Sequence[EvalItem],
    *,
    modes: Sequence[ChatMode | str],
    top_k: int | None = None,
    threshold: float | None = None,
    deps: Deps | None = None,
    retrieval_only: bool = False,
    use_judge: bool = False,
    tolerance: float = 0.0,
    dataset_name: str = "dataset",
) -> EvalReport:
    """Evaluate one or more answer modes over a dataset (e.g. grounded vs deep)."""
    settings = get_settings()
    resolved_top_k = top_k or settings.top_k
    resolved_threshold = (
        settings.retrieval_score_threshold if threshold is None else threshold
    )
    resolved_deps = deps or default_deps(retrieval_only=retrieval_only)

    reports = [
        evaluate_items(
            items,
            mode=mode,
            top_k=resolved_top_k,
            threshold=resolved_threshold,
            deps=resolved_deps,
            retrieval_only=retrieval_only,
            use_judge=use_judge,
            tolerance=tolerance,
        )
        for mode in modes
    ]
    return EvalReport(
        dataset=dataset_name,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        retrieval_only=retrieval_only,
        judge_enabled=use_judge and not retrieval_only,
        reports=reports,
    )


__all__ = ["Deps", "default_deps", "evaluate", "evaluate_items", "retrieve"]
