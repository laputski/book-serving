#!/usr/bin/env python3
"""Draw the icons and the logo of the book from the palette of the page.

The favicon is the 3×3 grid of the ragworld.org series; its filled squares
form a staircase, a cache that grows with every sequence. Written are
assets/favicon.svg and favicon.png (tools/assemble.py embeds both into the
page), apple-touch-icon.png (published beside the page) and logo.svg (README).

Usage: tools/make_icons.py
"""
from __future__ import annotations

import pathlib
import re
import struct
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ICON = ("..D", ".CD", "BCD")                                   # a layer letter per square, "." for an empty one
LOGO = ("A.....G", "AB...FG", "ABCDEFG", "..CDE..")             # the matrix of the cover
EMPTY = {"light": "#CFD3DA", "dark": "#39404A"}
GROUND = "#111317"


def palettes() -> dict[str, dict[str, str]]:
    """The layer colours of the light and of the dark theme, read from the page shell."""
    head = (ROOT / "parts" / "00-head.html").read_text(encoding="utf-8")
    found = [dict(re.findall(r"--s([A-G]):(#[0-9A-F]{6})", block)) for block in re.findall(r"\{[^{}]*--sA:[^{}]*\}", head)]
    return {"light": found[0] | {".": EMPTY["light"]}, "dark": found[1] | {".": EMPTY["dark"]}}


def svg(grid: tuple[str, ...], size: int, pitch: int, margin: int, label: str = "") -> str:
    colours = palettes()
    used = sorted(set("".join(grid)))

    def rules(theme: str) -> str:
        return "".join(f".{c.lower() if c != '.' else 'x'}{{fill:{colours[theme][c]}}}" for c in used)
    squares = "".join(
        f'<rect x="{margin + i * pitch}" y="{margin + j * pitch}" width="{size}" height="{size}" rx="{max(1, size // 8)}" '
        f'class="{c.lower() if c != "." else "x"}"/>' for j, row in enumerate(grid) for i, c in enumerate(row))
    width, height = (2 * margin + pitch * (n - 1) + size for n in (len(grid[0]), len(grid)))
    name = f' role="img" aria-label="{label}"' if label else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"{name}><style>{rules("light")}'
            f'@media(prefers-color-scheme:dark){{{rules("dark")}}}</style>{squares}</svg>\n')


def png(pixels: int, square: float, pitch: float, margin: float, ground: str | None) -> bytes:
    """The icon as a PNG: dark theme colours on a ground, light theme colours on transparency without one."""
    colours = palettes()["dark" if ground else "light"]

    def rgba(colour: str) -> bytes:
        return bytes.fromhex(colour[1:]) + b"\xff"
    back = rgba(ground) if ground else bytes(4)
    rows = bytearray()
    for y in range(pixels):
        rows.append(0)                                          # the row uses no filter
        for x in range(pixels):
            i, dx = divmod(x + 0.5 - margin, pitch)
            j, dy = divmod(y + 0.5 - margin, pitch)
            inside = 0 <= i < 3 and 0 <= j < 3 and dx < square and dy < square
            rows += rgba(colours[ICON[int(j)][int(i)]]) if inside else back

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", pixels, pixels, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b"")


def main() -> int:
    ASSETS.mkdir(exist_ok=True)
    (ASSETS / "favicon.svg").write_text(svg(ICON, 8, 10, 2), encoding="utf-8")
    (ASSETS / "logo.svg").write_text(svg(LOGO, 21, 24, 0, "Serving Large Language Models"), encoding="utf-8")
    (ASSETS / "favicon.png").write_bytes(png(32, 8, 10, 2, None))
    (ASSETS / "apple-touch-icon.png").write_bytes(png(180, 33, 41, 32.5, GROUND))
    print("written:", ", ".join(sorted(p.name for p in ASSETS.iterdir())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
