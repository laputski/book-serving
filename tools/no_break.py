#!/usr/bin/env python3
"""Keep a number and what belongs to it on one line of the assembled page.

A browser breaks a line at any ordinary space, so "1 870" and "7 %" may be torn
apart. tools/assemble.py calls this module while it builds the page: the spaces
inside a grouped number, between a number and its unit, around the sign in
"α = 0,7" and between "раздел"/"Section" and its number become no-break spaces.
Code, diagrams, scripts, styles and the inside of tags stay as written. A cell
of a table is narrow, so there only the digits of one number are kept together.
"""
from __future__ import annotations

import re

NBSP = "\u00a0"
SKIP = re.compile(r"<(pre|code|svg|script|style|title)\b.*?</\1>|<!--.*?-->|<[^>]+>", re.S)
UNITS = (r"%|[мнmn]?[сs]|мкс|µs|мин|min|[ТГМКTGMK]и?i?[БB](?:/[сs])?|[ГG](?:бит|bit)/[сs]|к?Вт|k?W|млн|млрд|трлн|"
         r"million|billion|trillion|токен\w*|tokens?|бит\w*|bits?|байт\w*|bytes?")
RULES = (
    (re.compile(r"(?<=\d) (?=\d{3}(?!\d))"), NBSP),
    (re.compile(rf"(?<=\d) (?=(?:{UNITS})(?!\w))"), NBSP),
    (re.compile(r"(?<!\w)([A-Za-zα-ω]) = (?=\d)"), rf"\1{NBSP}={NBSP}"),
    (re.compile(r"\b([Рр]аздел\w{0,2}|[Гг]лав\w{1,2}|Sections?|Chapters?) (?=\d)"), rf"\1{NBSP}"),
)


def no_break(text: str) -> str:
    in_table = False

    def prose(piece: str) -> str:
        for pattern, replacement in RULES[:1] if in_table else RULES:
            piece = pattern.sub(replacement, piece)
        return piece
    done, position = [], 0
    for skipped in SKIP.finditer(text):
        done += [prose(text[position:skipped.start()]), skipped.group()]
        position = skipped.end()
        if skipped.group().startswith(("<table", "</table")):
            in_table = not skipped.group().startswith("</")
    return "".join(done) + prose(text[position:])
