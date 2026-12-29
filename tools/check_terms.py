#!/usr/bin/env python3
"""The book's vocabulary, enforced where a machine can decide (data/terms.json).

  * "forbidden": a variant that the vocabulary replaces, per locale. Read
    everywhere except code, file names and the titles of cited sources.
  * abbreviations: the first occurrence in the prose of every chapter stands
    in parentheses after its expansion, "время до первого токена (TTFT)", or
    is followed by one, "TTFT (time to first token)". Headings, tables and
    diagram labels are not counted as first occurrences. An abbreviation in
    capitals that data/terms.json does not know is a violation as well: it
    has to be added either to "abbreviations" or to "common".

Usage: tools/check_terms.py [page.html] [--only=ch-N]
Exit codes: 0 — clean; 9 — violations, report on stdout.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from blocks import HEADINGS, blocks  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
CAPITALS = re.compile(r"(?<![\w-])[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*(?![\w])")
NOT_PROSE_TAGS = HEADINGS | {"td", "th", "text", "button"}
FRONT_MATTER = ("cover", "part-")


def expanded(text: str, start: int, end: int) -> bool:
    """Whether the occurrence at start:end stands in parentheses or is followed by them, directly or after its noun: "KV cache (key-value cache)"."""
    before = text[:start]
    inside = before.count("(") > before.count(")")
    return inside or re.match(r"[\w-]*,?\s*(?:[a-zа-я]+\s*)?\(", text[end:]) is not None


def check(page: str, terms: dict, only: str | None = None) -> list[str]:
    report: list[str] = []
    forbidden = {loc: [(re.compile(rf"(?<![\w-])(?:{t['pattern']})(?!\w)", re.I), t["use"]) for t in terms["forbidden"][loc]]
                 for loc in ("ru", "en")}
    common = set(terms["common"])
    special = re.compile(r"(?<![\w-])(?:" + "|".join(sorted(map(re.escape, terms["abbreviations"]), key=len, reverse=True)) + r")(?!\w)")
    seen: set[tuple[str, str, str]] = set()
    for block in blocks(page):
        if only and block.chapter != only:
            continue
        text = " ".join(block.prose().split())
        if text.startswith("TODO-BOOK"):
            continue                              # an unwritten place, reported by check_isomorphism.py
        where = f"- {block.locale} {block.chapter}: "
        for rx, use in forbidden[block.locale]:
            report += [f"{where}«{m[0]}», use «{use}» in «{text[max(0, m.start() - 30):m.end() + 30]}»" for m in rx.finditer(text)]
        if block.svg or block.tag in NOT_PROSE_TAGS or block.chapter.startswith(FRONT_MATTER):
            continue
        for m in CAPITALS.finditer(text):
            if m[0] not in common and m[0].rstrip("s") not in terms["abbreviations"]:
                report.append(f"{where}unknown abbreviation {m[0]} in «{text[max(0, m.start() - 30):m.end() + 30]}»")
        if block.chapter.startswith("app-"):
            continue                              # the appendices are read as reference tables
        for m in special.finditer(text):
            key = (block.locale, block.chapter, m[0])
            if key not in seen:
                seen.add(key)
                if not expanded(text, m.start(), m.end()):
                    report.append(f"{where}{m[0]} is not expanded at its first mention in «{text[max(0, m.start() - 40):m.end() + 30]}»")
    return report


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")), None)
    page = pathlib.Path(args[0] if args else ROOT / "serving-advanced.html")
    terms = json.loads((ROOT / "data" / "terms.json").read_text(encoding="utf-8"))
    report = check(page.read_text(encoding="utf-8"), terms, only)
    if not report:
        print(f"terms: ok ({len(terms['abbreviations'])} abbreviations)")
        return 0
    print("## Forbidden variants or unexplained abbreviations (data/terms.json)\n")
    print("\n".join(report))
    return 9


if __name__ == "__main__":
    sys.exit(main())
