"""Readable blocks of the assembled page, for the checks that read prose.

A block is the text of one paragraph, list item, table cell, heading, caption
or diagram label, together with where it stands and with the number mark
(data-kind, data-ref) in force at every character. Code listings, file
names and scripts are skipped; inline code is kept but flagged.
"""
from __future__ import annotations

import html.parser
from collections.abc import Iterator
from dataclasses import dataclass, field

BREAKS = {"p", "li", "td", "th", "dt", "dd", "h1", "h2", "h3", "h4", "figcaption", "summary", "div", "text",
          "section", "button", "tr", "ul", "ol", "dl", "table", "figure", "label", "g", "svg", "tspan", "span.at"}
SKIPPED = {"pre", "script", "style", "title"}
VOID = {"br", "hr", "img", "input", "link", "meta", "wbr"}
HEADINGS = {"h1", "h2", "h3", "h4"}


@dataclass(frozen=True)
class Mark:
    kind: str
    ref: str


@dataclass
class Block:
    locale: str
    chapter: str
    tag: str                                   # the element that holds the text
    svg: bool
    text: str = ""
    marks: list[Mark | None] = field(default_factory=list)
    code: list[bool] = field(default_factory=list)      # inside <code> or a cited title

    def prose(self) -> str:
        """The text with inline code and cited titles blanked out."""
        return "".join(" " if c else ch for ch, c in zip(self.text, self.code, strict=True))


class _Reader(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, dict[str, str]]] = []
        self.done: list[Block] = []
        self.current: Block | None = None

    def _attr(self, name: str) -> str:
        return next((a[name] for _, a in reversed(self.stack) if name in a), "")

    def _within(self, tags: set[str]) -> str:
        return next((t for t, _ in reversed(self.stack) if t in tags), "")

    def _flush(self) -> None:
        if self.current is not None and self.current.text.strip():
            self.done.append(self.current)
        self.current = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in BREAKS:
            self._flush()
        if tag not in VOID:
            self.stack.append((tag, {k: v or "" for k, v in attrs}))
        caption = dict(attrs).get("data-caption")
        if caption and self._attr("data-locale"):
            self._flush()
            self._add(caption)
            self._flush()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        return

    def handle_endtag(self, tag: str) -> None:
        if tag in BREAKS:
            self._flush()
        while self.stack:
            top, _ = self.stack.pop()
            if top == tag:
                break

    def _add(self, data: str) -> None:
        if self.current is None:
            chapter = next((a.get("id", "") for t, a in reversed(self.stack) if t == "section"), "")
            holder = self._within(BREAKS)
            self.current = Block(self._attr("data-locale"), chapter, holder, bool(self._within({"svg"})))
        mark = next((Mark(a["data-kind"], self._ref()) for _, a in reversed(self.stack) if "data-kind" in a), None)
        code = bool(self._within({"code"})) or any(
            "src" in a.get("class", "").split() or "file" in a.get("class", "").split() for _, a in self.stack)
        self.current.text += data
        self.current.marks += [mark] * len(data)
        self.current.code += [code] * len(data)

    def _ref(self) -> str:
        return self._attr("data-ref")

    def handle_data(self, data: str) -> None:
        if self._attr("data-locale") and not self._within(SKIPPED):
            self._add(data)


def blocks(page: str) -> Iterator[Block]:
    reader = _Reader()
    reader.feed(page)
    reader.close()
    reader._flush()
    yield from reader.done
