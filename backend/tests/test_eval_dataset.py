"""Tests for JSONL dataset loading and validation."""

from __future__ import annotations

import json

import pytest

from backend.app.evaluation.dataset import items_by_video, load_dataset


def write_dataset(tmp_path, lines: list[str]):
    path = tmp_path / "dataset.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_load_normalizes_urls_and_skips_comments_and_blanks(tmp_path) -> None:
    path = write_dataset(
        tmp_path,
        [
            "# a comment",
            "",
            json.dumps(
                {
                    "id": "a",
                    "video_id": "https://youtu.be/dQw4w9WgXcQ",
                    "question": "Q?",
                    "keywords": ["x"],
                }
            ),
            json.dumps(
                {
                    "id": "b",
                    "video_id": "dQw4w9WgXcQ",
                    "question": "Q2?",
                    "relevant_windows": [{"start": 0, "end": 5}],
                }
            ),
        ],
    )

    items = load_dataset(path)

    assert [item.id for item in items] == ["a", "b"]
    assert items[0].video_id == "dQw4w9WgXcQ"
    assert items[1].video_id == "dQw4w9WgXcQ"
    assert items[1].relevant_windows[0].end == 5


def test_load_rejects_duplicate_ids(tmp_path) -> None:
    path = write_dataset(
        tmp_path,
        [
            json.dumps({"id": "dup", "video_id": "AAAAAAAAAAA", "question": "Q", "keywords": ["x"]}),
            json.dumps({"id": "dup", "video_id": "AAAAAAAAAAA", "question": "Q", "keywords": ["x"]}),
        ],
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(path)


def test_load_rejects_invalid_json_with_line_number(tmp_path) -> None:
    path = write_dataset(tmp_path, ["{not json"])
    with pytest.raises(ValueError, match="invalid JSON"):
        load_dataset(path)


def test_load_rejects_empty_dataset(tmp_path) -> None:
    path = write_dataset(tmp_path, ["# only comments", ""])
    with pytest.raises(ValueError, match="no evaluation items"):
        load_dataset(path)


def test_load_rejects_item_without_labels(tmp_path) -> None:
    path = write_dataset(
        tmp_path,
        [json.dumps({"id": "x", "video_id": "AAAAAAAAAAA", "question": "Q?"})],
    )
    with pytest.raises(ValueError, match="invalid item"):
        load_dataset(path)


def test_load_rejects_bad_video_id(tmp_path) -> None:
    path = write_dataset(
        tmp_path,
        [
            json.dumps(
                {"id": "x", "video_id": "not-a-url", "question": "Q?", "keywords": ["x"]}
            )
        ],
    )
    with pytest.raises(ValueError, match="invalid video_id"):
        load_dataset(path)


def test_items_by_video_groups_in_order(tmp_path) -> None:
    path = write_dataset(
        tmp_path,
        [
            json.dumps({"id": "a1", "video_id": "AAAAAAAAAAA", "question": "Q", "keywords": ["x"]}),
            json.dumps({"id": "b1", "video_id": "BBBBBBBBBBB", "question": "Q", "keywords": ["x"]}),
            json.dumps({"id": "a2", "video_id": "AAAAAAAAAAA", "question": "Q", "keywords": ["x"]}),
        ],
    )

    grouped = items_by_video(load_dataset(path))

    assert list(grouped) == ["AAAAAAAAAAA", "BBBBBBBBBBB"]
    assert [item.id for item in grouped["AAAAAAAAAAA"]] == ["a1", "a2"]
