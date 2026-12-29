#!/usr/bin/env python3
"""Renumber the line references of the annotations under a listing.

An annotation row is ``<div><span class="at">строка N</span>…`` (or ``line N``).
Authors may write ``<span class="at" data-anchor="unique code fragment">строка ?</span>``:
this tool finds the fragment inside the figure's code, replaces ``?`` with the
1-based line number, and keeps ``data-anchor`` so the reference survives edits.
Rows without ``data-anchor`` are left untouched.

With --check nothing is written: a stale or missing line number is reported,
and so is a row that has no number at all.

Usage: tools/gloss_lines.py [--check] [files…]   (default: every file of parts/)
Exit codes: 0 — clean; 1 — an anchor that matches no line or several; 16 — stale numbers (--check).
"""
from __future__ import annotations

import html
import pathlib
import re
import sys

FIGURE = re.compile(r'(<figure class="code"[^>]*>)(.*?)(</figure>)', re.S)
CODE = re.compile(r"<pre><code>(.*?)</code></pre>", re.S)
ROW = re.compile(r"""<span class="at" (data-anchor=(?:"([^"]+)"|'([^']+)'))>(строка|line) [^<]*</span>""")
UNNUMBERED = re.compile(r'<span class="at"[^>]*>(?:строка|line) (?!\d)[^<]*</span>')


def renumber(text: str) -> tuple[str, int, list[str]]:
    fixed = 0
    problems: list[str] = []

    def per_figure(m: re.Match[str]) -> str:
        nonlocal fixed
        body = m.group(2)
        code = CODE.search(body)
        if not code:
            return m.group(0)
        lines = html.unescape(code.group(1)).strip("\n").splitlines()

        def per_row(r: re.Match[str]) -> str:
            nonlocal fixed
            anchor = html.unescape(r.group(2) or r.group(3))
            hits = [i for i, line in enumerate(lines, 1) if anchor in line]
            if len(hits) != 1:
                problems.append(f"anchor `{anchor}`: {len(hits)} matches")
                return r.group(0)
            fixed += 1
            return f'<span class="at" {r.group(1)}>{r.group(4)} {hits[0]}</span>'
        return m.group(1) + ROW.sub(per_row, body) + m.group(3)

    return FIGURE.sub(per_figure, text), fixed, problems


def main() -> int:
    check = "--check" in sys.argv[1:]
    names = [a for a in sys.argv[1:] if a != "--check"] or sorted(map(str, pathlib.Path("parts").glob("*/*.html")))
    bad = stale = 0
    for name in names:
        path = pathlib.Path(name)
        text = path.read_text(encoding="utf-8")
        out, fixed, problems = renumber(text)
        problems += [f"no line number: {m.group()}" for m in UNNUMBERED.finditer(out)]
        if not check:
            path.write_text(out, encoding="utf-8")
            print(f"{path}: {fixed} references renumbered")
        elif out != text:
            stale += 1
            print(f"{path}: line references are stale, run tools/gloss_lines.py")
        for p in problems:
            print(f"  {path}: {p}")
            bad += 1
    if check and not bad and not stale:
        print(f"line references: ok ({len(names)} files)")
    return 1 if bad else 16 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
