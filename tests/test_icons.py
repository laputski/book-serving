"""The page carries its icon inside, and the icon follows the palette of the page."""
from __future__ import annotations

import base64
import re

from assemble import assemble
from conftest import ROOT
from make_icons import ICON, palettes, svg

HEAD = (ROOT / "parts" / "00-head.html").read_text(encoding="utf-8")


def embedded(page: str) -> dict[str, bytes]:
    return {media: base64.b64decode(data) for media, data in re.findall(r'rel="icon" href="data:([^;]+);base64,([^"]+)"', page)}


def test_the_icons_are_embedded():
    icons = embedded(assemble(HEAD))
    assert icons["image/svg+xml"] == (ROOT / "assets" / "favicon.svg").read_bytes()
    assert icons["image/png"].startswith(b"\x89PNG")


def test_the_icon_matches_the_palette():
    # Fails when a layer colour of the page changes and tools/make_icons.py was not run again.
    assert (ROOT / "assets" / "favicon.svg").read_text(encoding="utf-8") == svg(ICON, 8, 10, 2)
    assert set(palettes()["light"]) == set("ABCDEFG.")
