"""Module 2: text-based chunking with overlap, preserving timestamps."""

from __future__ import annotations

from typing import Sequence

from ..models.chunk import TranscriptChunk
from ..models.transcript import TranscriptSegment

DEFAULT_CHUNK_SIZE_CHARS = 1200
DEFAULT_OVERLAP_CHARS = 180


def chunk_segments(
    segments: Sequence[TranscriptSegment],
    video_id: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE_CHARS,
    overlap: int = DEFAULT_OVERLAP_CHARS,
) -> list[TranscriptChunk]:
    """Group consecutive segments into chunks of ~``chunk_size`` characters.

    - Segments are merged until adding the next would exceed ``chunk_size``
      (a single oversized segment still becomes its own chunk).
    - ``overlap`` characters of tail context are carried into the next chunk so
      no topic is cut off exactly at a boundary.
    - Each chunk keeps the time range of its first/last segment.
    """
    if not segments:
        return []

    texts = [segment.text for segment in segments]
    chunks: list[TranscriptChunk] = []
    i = 0
    index = 0

    while i < len(segments):
        j = i
        length = 0
        # Take segments until the budget is full (always take at least one).
        while j < len(segments) and length + len(texts[j]) + 1 <= chunk_size:
            length += len(texts[j]) + 1
            j += 1
        if j == i:
            j = i + 1

        chunk_text = " ".join(texts[i:j])
        chunks.append(
            TranscriptChunk(
                chunk_id=f"{video_id}#{index}",
                video_id=video_id,
                chunk_index=index,
                text=chunk_text,
                start=round(segments[i].start, 3),
                end=round(segments[j - 1].end, 3),
                segment_start_idx=i,
                segment_end_idx=j - 1,
            )
        )
        index += 1

        # Carry over ~`overlap` chars of tail context for the next chunk.
        k = j
        carried = 0
        while k > i and carried < overlap:
            carried += len(texts[k - 1]) + 1
            k -= 1
        # Always advance to guarantee termination.
        i = max(k, i + 1)

    return chunks
