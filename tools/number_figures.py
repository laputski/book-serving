#!/usr/bin/env python3
"""Number the diagrams of the assembled book.

Authors write ``<b>Диаграмма {{DIA}}.</b>`` and ``<b>Diagram {{DIA}}.</b>``;
the numbering is continuous inside each locale and restarts at every
``<div class="locale"`` boundary, so both locales number their diagrams
identically. tools/assemble.py calls it while it builds the page.
"""
from __future__ import annotations

import itertools
import re

MARKER = '<div class="locale"'
PLACEHOLDER = re.compile(r"\{\{DIA\}\}")


def split_locales(text: str) -> list[str]:
    """The text before the first locale, then one piece per locale."""
    first, *rest = text.split(MARKER)
    return [first, *(MARKER + piece for piece in rest)]


def number(text: str) -> str:
    def numbered(piece: str) -> str:
        counter = itertools.count(1)
        return PLACEHOLDER.sub(lambda _: str(next(counter)), piece)
    first, *rest = split_locales(text)
    return first + "".join(numbered(piece) for piece in rest)
