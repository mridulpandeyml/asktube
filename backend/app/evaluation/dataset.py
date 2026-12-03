"""Load labeled evaluation items from JSONL.

Each line is one JSON object accepted by :class:`EvalItem`; ``video_id`` may be
a bare ID or any YouTube URL (it is normalized). Blank lines and lines starting
with ``#`` are ignored, so datasets can carry comments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from pydantic import ValidationError

from ..models.chat import ChatMode
from ..services.transcript import extract_video_id
from .models import EvalItem

#: Modes evaluated by default when the CLI is asked for "both".
ALL_MODES: tuple[ChatMode, ChatMode] = (
    "transcript_grounded",
    "contextual_deep_explanation",
)


def load_dataset(path: str | Path) -> list[EvalItem]:
    """Read and validate a JSONL dataset.

    Raises:
        ValueError: on invalid JSON, invalid items, duplicate IDs or an empty set.
    """
    source = Path(path)
    items: list[EvalItem] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{source}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(data, dict):
                raise ValueError(f"{source}:{line_number}: expected a JSON object")
            if "video_id" in data:
                try:
                    data["video_id"] = extract_video_id(str(data["video_id"]))
                except Exception as exc:  # noqa: BLE001 - re-raised with location
                    raise ValueError(
                        f"{source}:{line_number}: invalid video_id: {exc}"
                    ) from exc
            try:
                items.append(EvalItem(**data))
            except ValidationError as exc:
                raise ValueError(
                    f"{source}:{line_number}: invalid item: {exc}"
                ) from exc

    if not items:
        raise ValueError(f"{source}: no evaluation items found")

    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"{source}: duplicate item id {item.id!r}")
        seen.add(item.id)
    return items


def items_by_video(items: Iterable[EvalItem]) -> dict[str, list[EvalItem]]:
    """Group items by normalized video ID (preserving order)."""
    grouped: dict[str, list[EvalItem]] = {}
    for item in items:
        grouped.setdefault(item.video_id, []).append(item)
    return grouped


__all__ = ["ALL_MODES", "items_by_video", "load_dataset"]
