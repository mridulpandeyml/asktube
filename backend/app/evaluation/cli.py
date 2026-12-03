"""CLI: run evaluations, sweeps and reports.

Examples
--------
    python -m backend.app.evaluation --dataset evaluation/dataset.example.jsonl --retrieval-only
    python -m backend.app.evaluation --dataset evaluation/dataset.example.jsonl --mode both --judge
    python -m backend.app.evaluation --dataset evaluation/dataset.example.jsonl \
        --sweep-top-k 3,6,10 --sweep-chunking 800,1200,1600
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Sequence

from ..config import get_settings
from ..exceptions import AskTubeError
from ..services import indexing, transcript as transcript_service
from .chunking_sweep import DEFAULT_SIZES, sweep_chunking
from .dataset import ALL_MODES, items_by_video, load_dataset
from .models import EvalItem
from .report import render_markdown, write_report
from .runner import Deps, default_deps, evaluate

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.app.evaluation",
        description="Evaluate askTube retrieval, citations and answers on a labeled dataset.",
    )
    parser.add_argument(
        "--dataset", required=True, help="JSONL dataset with labeled questions"
    )
    parser.add_argument(
        "--mode",
        choices=["both", "transcript_grounded", "contextual_deep_explanation"],
        default="both",
        help="Answer mode(s) to evaluate (default: both, for comparison)",
    )
    parser.add_argument(
        "--top-k", type=int, default=None, help="Override retrieval top_k"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the retrieval score threshold",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Score answers with Gemini-as-judge (extra API calls)",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip answer generation and the judge (no Gemini calls)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Evaluate only the first N items"
    )
    parser.add_argument(
        "--video-id", default=None, help="Evaluate only items for one video"
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest dataset videos into the vector store before evaluating",
    )
    parser.add_argument("--json", dest="json_path", help="Write the report as JSON")
    parser.add_argument(
        "--markdown", dest="markdown_path", help="Write the report as Markdown"
    )
    parser.add_argument(
        "--sweep-top-k",
        default=None,
        help="Comma-separated top_k values for a retrieval-only sweep (e.g. 3,6,10)",
    )
    parser.add_argument(
        "--sweep-chunking",
        default=None,
        help="Comma-separated chunk sizes for an in-memory chunking sweep (e.g. 800,1200)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _parse_ints(value: str) -> list[int]:
    numbers = [int(part) for part in value.split(",") if part.strip()]
    if not numbers:
        raise SystemExit(f"No numbers in {value!r}")
    return numbers


def _ingest_videos(items: Sequence[EvalItem]) -> None:
    for video_id in sorted({item.video_id for item in items}):
        try:
            transcript = asyncio.run(transcript_service.extract_video(video_id))
            result = indexing.index_video(transcript)
            state = "indexed" if result.indexed else "already indexed"
            print(
                f"  {video_id}: {state} ({result.segment_count} segments, "
                f"{result.chunk_count} chunks)"
            )
        except AskTubeError as exc:
            print(f"  {video_id}: ingest failed ({exc.code}): {exc.message}")


def _sweep_top_k(
    items: Sequence[EvalItem], values: Sequence[int], *, deps: Deps
) -> None:
    print("\n## top_k sweep (retrieval only)\n")
    print("| top_k | Items | Recall@k | MRR | Hit@k | Precision@k |")
    print("|---|---|---|---|---|---|")
    for k in values:
        report = evaluate(
            items,
            modes=["transcript_grounded"],
            top_k=k,
            deps=deps,
            retrieval_only=True,
            dataset_name="sweep",
        )
        agg = report.reports[0].aggregate

        def fmt(value: float | None) -> str:
            return "-" if value is None else f"{value:.3f}"

        print(
            f"| {k} | {agg.items} | {fmt(agg.recall_at_k)} | {fmt(agg.mrr)} | "
            f"{fmt(agg.hit_at_k)} | {fmt(agg.precision_at_k)} |"
        )


def _sweep_chunking(
    items: Sequence[EvalItem],
    sizes: Sequence[int],
    *,
    top_k: int,
    embedder,
) -> None:
    print("\n## chunk-size sweep (retrieval only, in memory)\n")
    print("| video | chunk size | overlap | chunks | Items | Recall@k | MRR | Hit@k |")
    print("|---|---|---|---|---|---|---|---|")
    for video_id, video_items in items_by_video(items).items():
        try:
            transcript = asyncio.run(transcript_service.extract_video(video_id))
        except AskTubeError as exc:
            print(f"| {video_id} | - | - | - | - | transcript failed ({exc.code}) | | |")
            continue
        for result in sweep_chunking(
            transcript, video_items, embedder, sizes=sizes, top_k=top_k
        ):
            def fmt(value: float | None) -> str:
                return "-" if value is None else f"{value:.3f}"

            print(
                f"| {video_id} | {result.chunk_size} | {result.overlap} | "
                f"{result.chunk_count} | {result.items} | {fmt(result.recall_at_k)} | "
                f"{fmt(result.mrr)} | {fmt(result.hit_at_k)} |"
            )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        items = load_dataset(args.dataset)
        if args.video_id:
            video_id = transcript_service.extract_video_id(args.video_id)
            items = [item for item in items if item.video_id == video_id]
            if not items:
                raise SystemExit(f"No dataset items for video {video_id}")
        if args.limit:
            items = items[: args.limit]

        if args.ingest:
            print("Ingesting dataset videos...")
            _ingest_videos(items)

        modes = list(ALL_MODES) if args.mode == "both" else [args.mode]
        deps = default_deps(retrieval_only=args.retrieval_only)

        report = evaluate(
            items,
            modes=modes,
            top_k=args.top_k,
            threshold=args.threshold,
            deps=deps,
            retrieval_only=args.retrieval_only,
            use_judge=args.judge,
            dataset_name=args.dataset,
        )
        print(render_markdown(report))
        if args.json_path or args.markdown_path:
            write_report(
                report,
                json_path=args.json_path,
                markdown_path=args.markdown_path,
            )

        settings = get_settings()
        resolved_top_k = args.top_k or settings.top_k
        if args.sweep_top_k:
            _sweep_top_k(items, _parse_ints(args.sweep_top_k), deps=deps)
        if args.sweep_chunking:
            _sweep_chunking(
                items,
                _parse_ints(args.sweep_chunking),
                top_k=resolved_top_k,
                embedder=deps.embedder,
            )
        return 0
    except AskTubeError as exc:
        print(f"error [{exc.code}]: {exc.message}")
        if exc.detail:
            print(f"detail: {exc.detail}")
        return 2


if __name__ == "__main__":  # pragma: no cover - thin wrapper
    raise SystemExit(main())
