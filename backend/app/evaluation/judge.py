"""Gemini-as-judge scoring for Phase 7 (rubric: groundedness/relevance/faithfulness).

The judge is deliberately optional and defensive: a failed or malformed judge
call records an error on the item instead of aborting the evaluation run.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Sequence

from ..exceptions import AskTubeError
from ..models.chunk import ScoredChunk
from .models import EvalItem, JudgeScore

logger = logging.getLogger(__name__)

JUDGE_SYSTEM = (
    "You are a strict, fair evaluator of answers about a YouTube video. "
    "Use only the supplied transcript excerpts as evidence. "
    "Score each dimension from 1 (bad) to 5 (excellent):\n"
    "- groundedness: every factual claim is supported by the excerpts\n"
    "- relevance: the answer actually answers the question\n"
    "- faithfulness: the answer does not contradict the excerpts\n"
    'Return ONLY a JSON object: {"groundedness": n, "relevance": n, '
    '"faithfulness": n, "reason": "one short sentence"}'
)

MAX_EXCERPTS = 8
MAX_EXCERPT_CHARS = 900


def build_judge_prompt(
    item: EvalItem, answer: str, hits: Sequence[ScoredChunk]
) -> str:
    """Assemble the judge prompt with the question, excerpts and candidate answer."""
    excerpts = []
    for index, hit in enumerate(hits[:MAX_EXCERPTS], start=1):
        text = " ".join(hit.chunk.text.split())
        if len(text) > MAX_EXCERPT_CHARS:
            text = text[: MAX_EXCERPT_CHARS - 1] + "…"
        excerpts.append(f"[{index}] {text}")
    context = "\n\n".join(excerpts) or "(no excerpts retrieved)"
    reference = item.reference_answer or "(no reference answer provided)"
    return (
        f"Question: {item.question}\n\n"
        f"Reference answer: {reference}\n\n"
        f"Transcript excerpts:\n\n{context}\n\n"
        f"Candidate answer:\n{answer}\n\n"
        "Return the JSON object only."
    )


def _clamp_score(value: Any) -> int | None:
    """Coerce a judge score to an int in 1..5, or None when unusable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    score = int(round(float(value)))
    return score if 1 <= score <= 5 else None


def parse_judge_response(raw: str) -> JudgeScore:
    """Parse the judge's JSON reply, tolerating prose and code fences."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return JudgeScore(error="judge response contained no JSON object")
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        return JudgeScore(error=f"judge JSON parse error: {exc.msg}")
    if not isinstance(data, dict):
        return JudgeScore(error="judge JSON was not an object")

    groundedness = _clamp_score(data.get("groundedness"))
    relevance = _clamp_score(data.get("relevance"))
    faithfulness = _clamp_score(data.get("faithfulness"))
    scores = [score for score in (groundedness, relevance, faithfulness) if score]
    reason = data.get("reason")
    return JudgeScore(
        groundedness=groundedness,
        relevance=relevance,
        faithfulness=faithfulness,
        overall=(sum(scores) / len(scores)) if scores else None,
        reason=str(reason)[:300] if reason is not None else None,
    )


def judge_answer(
    client: Any,
    item: EvalItem,
    answer: str,
    hits: Sequence[ScoredChunk],
) -> JudgeScore:
    """Ask Gemini to score one answer; never raises (errors land on the score)."""
    try:
        raw = client.generate(build_judge_prompt(item, answer, hits), system=JUDGE_SYSTEM)
    except AskTubeError as exc:
        logger.warning("Judge call failed for %s: %s", item.id, exc.code)
        return JudgeScore(error=exc.code)
    except Exception as exc:  # noqa: BLE001 - evaluation must keep going
        logger.warning("Judge call failed for %s: %s", item.id, exc)
        return JudgeScore(error=str(exc)[:200])
    return parse_judge_response(raw)


__all__ = [
    "JUDGE_SYSTEM",
    "build_judge_prompt",
    "judge_answer",
    "parse_judge_response",
]
