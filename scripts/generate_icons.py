"""Generate the askTube extension icons as PNGs (pure Python, no Pillow).

Design: a dark rounded square with a red play triangle - readable down to 16px.
Run with:  python -m scripts.generate_icons
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "extension" / "icons"
SIZES = (16, 32, 48, 128)

BACKGROUND = (16, 16, 20)
ACCENT = (255, 77, 109)
SUPERSAMPLE = 4


def _in_rounded_rect(x: float, y: float, w: float, h: float, radius: float) -> bool:
    cx = min(max(x, radius), w - radius)
    cy = min(max(y, radius), h - radius)
    return (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius


def _in_triangle(
    x: float,
    y: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
) -> bool:
    d1 = (x - bx) * (ay - by) - (ax - bx) * (y - by)
    d2 = (x - cx) * (by - cy) - (bx - cx) * (y - cy)
    d3 = (x - ax) * (cy - ay) - (cx - ax) * (y - ay)
    has_negative = d1 < 0 or d2 < 0 or d3 < 0
    has_positive = d1 > 0 or d2 > 0 or d3 > 0
    return not (has_negative and has_positive)


def _pixel(size: int, x: int, y: int) -> tuple[int, int, int, int]:
    background_hits = 0
    triangle_hits = 0
    samples = SUPERSAMPLE * SUPERSAMPLE
    radius = size * 0.22

    for sy in range(SUPERSAMPLE):
        for sx in range(SUPERSAMPLE):
            px = x + (sx + 0.5) / SUPERSAMPLE
            py = y + (sy + 0.5) / SUPERSAMPLE
            if not _in_rounded_rect(px, py, size, size, radius):
                continue
            background_hits += 1
            if _in_triangle(
                px,
                py,
                size * 0.38,
                size * 0.27,
                size * 0.38,
                size * 0.73,
                size * 0.74,
                size * 0.50,
            ):
                triangle_hits += 1

    if background_hits == 0:
        return (0, 0, 0, 0)

    triangle_ratio = triangle_hits / background_hits
    red = round(BACKGROUND[0] * (1 - triangle_ratio) + ACCENT[0] * triangle_ratio)
    green = round(BACKGROUND[1] * (1 - triangle_ratio) + ACCENT[1] * triangle_ratio)
    blue = round(BACKGROUND[2] * (1 - triangle_ratio) + ACCENT[2] * triangle_ratio)
    alpha = round(255 * background_hits / samples)
    return (red, green, blue, alpha)


def render_png(size: int) -> bytes:
    """Render one square RGBA PNG."""
    raw = bytearray()
    for y in range(size):
        raw.append(0)  # filter type 0 (none)
        for x in range(size):
            raw.extend(_pixel(size, x, y))

    def chunk(tag: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)  # 8-bit RGBA
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate askTube extension icons")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    for size in SIZES:
        path = output / f"icon{size}.png"
        path.write_bytes(render_png(size))
        print(f"wrote {path} ({size}x{size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
