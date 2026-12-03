"""Render evaluation reports as Markdown and write JSON/Markdown files."""

from __future__ import annotations

from pathlib import Path

from .models import EvalReport, ModeReport


def _fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _truncate(text: str, limit: int = 60) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _summary_table(report: EvalReport) -> list[str]:
    lines = [
        "| Mode | Items | Answered | Recall@k | MRR | Hit@k | Precision@k | Citation P | Citation R | Timestamp hit | Keyword R | Judge overall |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode_report in report.reports:
        agg = mode_report.aggregate
        lines.append(
            "| {mode} | {items} | {answered} | {recall} | {mrr} | {hit} | {precision} | "
            "{cite_p} | {cite_r} | {ts} | {kw} | {judge} |".format(
                mode=mode_report.mode,
                items=agg.items,
                answered=agg.answered,
                recall=_fmt(agg.recall_at_k),
                mrr=_fmt(agg.mrr),
                hit=_fmt(agg.hit_at_k),
                precision=_fmt(agg.precision_at_k),
                cite_p=_fmt(agg.citation_precision),
                cite_r=_fmt(agg.citation_recall),
                ts=_fmt(agg.timestamp_hit_rate),
                kw=_fmt(agg.keyword_recall),
                judge=_fmt(agg.judge_overall, 2),
            )
        )
    return lines


def _item_table(mode_report: ModeReport) -> list[str]:
    lines = [
        "| Item | Question | Recall | MRR | Citation P | Citation R | Keyword R | Judge | Error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for item in mode_report.items:
        lines.append(
            "| {id} | {question} | {recall} | {mrr} | {cite_p} | {cite_r} | {kw} | {judge} | {error} |".format(
                id=item.item_id,
                question=_truncate(item.question),
                recall=_fmt(item.retrieval.recall_at_k),
                mrr=_fmt(item.retrieval.mrr),
                cite_p=_fmt(item.citation_metrics.citation_precision),
                cite_r=_fmt(item.citation_metrics.citation_recall),
                kw=_fmt(item.answer_metrics.keyword_recall),
                judge=_fmt(item.judge.overall, 2) if item.judge else "-",
                error=item.error or "-",
            )
        )
    return lines


def render_markdown(report: EvalReport) -> str:
    """Full human-readable report: summary across modes, then per-item detail."""
    lines = [
        "# askTube evaluation report",
        "",
        f"- **Dataset:** {report.dataset}",
        f"- **Created:** {report.created_at}",
        f"- **Retrieval only:** {report.retrieval_only}",
        f"- **Gemini judge:** {report.judge_enabled}",
        "",
        "## Summary",
        "",
        *_summary_table(report),
        "",
    ]
    for mode_report in report.reports:
        lines.extend(
            [
                f"## {mode_report.mode}",
                "",
                f"Model: `{mode_report.model}` | top_k: {mode_report.top_k}",
                "",
                *_item_table(mode_report),
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_report(
    report: EvalReport,
    *,
    json_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
) -> None:
    """Persist the report as JSON and/or Markdown."""
    if json_path:
        Path(json_path).write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
    if markdown_path:
        Path(markdown_path).write_text(render_markdown(report), encoding="utf-8")


__all__ = ["render_markdown", "write_report"]
