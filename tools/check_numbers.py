#!/usr/bin/env python3
"""Every performance number of the book carries its kind and its basis.

A number is marked by data-kind and data-ref on itself (<data …>) or on any
enclosing element (a paragraph, a table cell, a whole table, a figure):

  measured  data-ref="m1:key"    a value of data/measurements/m1.json; the
                                 values are recomputed from the raw runs by
                                 summarise() of the measurement script
  cited     data-ref="source-id" a number listed under "facts" of the source
                                 in data/anchors.json
  computed  data-ref="listing"   a number printed by that listing of the same
                                 chapter ("ch-1/listing" names another chapter)
  required  data-ref="CF6"       a number listed under "facts" of the customer
                                 in data/spec.json

A number with a unit of time, speed or bandwidth outside any mark is a
violation. Inside a mark, every number with a unit and every number of a
table cell must be found in the basis. Diagram labels are read as well.

Usage: tools/check_numbers.py [page.html] [directory of outputs.json] [--only=ch-N]
Exit codes: 0 — all supported; 14 — violations, report on stdout.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from blocks import Block, Mark, blocks  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
KINDS = ("measured", "cited", "computed", "required")
SPACE = "[ \u00a0\u202f]"
NUMBER = {
    "ru": rf"\d{{1,3}}(?:{SPACE}\d{{3}})+(?:,\d+)?(?!\d)|\d+(?:,\d+)?",
    "en": r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|\d+(?:\.\d+)?",
}
PERFORMANCE = {
    "ru": r"токен\w*(?:/с|\s+в\s+секунду)|запрос\w*(?:/с|\s+в\s+секунду)|мс|мкс|с|секунд\w*|[КМГТ]и?Б/с|Гбит/с",
    "en": r"tokens?(?:/s|\s+(?:per|a)\s+second)|requests?(?:/s|\s+(?:per|a)\s+second)|ms|µs|s|seconds?|[KMGT]i?B/s|Gbit/s",
}
OTHER = {"ru": r"[КМГТ]и?Б|%|кВт|Вт", "en": r"[KMGT]i?B|%|per\s+cent|kW|W"}
FIELDS = ("id", "date", "model", "server", "accelerator", "os", "config", "load_profile", "script", "raw", "results")


def pattern(locale: str, units: str | None) -> re.Pattern[str]:
    tail = rf"(?:{SPACE}|-)?(?:{units})(?![\w/])" if units else r"(?![\w.,]*\w)"
    return re.compile(rf"(?<![\w.,])(?:{NUMBER[locale]}){tail}")


def value(text: str, locale: str) -> tuple[float, int]:
    """The number at the start of ``text`` and how many decimals it shows."""
    found = re.match(NUMBER[locale], text)
    assert found is not None
    digits = re.sub(SPACE, "", found[0])
    digits = digits.replace(",", ".") if locale == "ru" else digits.replace(",", "")
    return float(digits), len(digits.partition(".")[2])


def numbers(text: str) -> set[float]:
    """All numbers of a plain text, read both ways: 1 234.5 and 1,234.5, and 4,5 as 4.5."""
    out = {float(m.replace(",", "").replace(" ", "")) for m in re.findall(r"\d{1,3}(?:[ ,]\d{3})+(?:\.\d+)?(?!\d)|\d+(?:\.\d+)?", text)}
    return out | {float(m.replace(",", ".")) for m in re.findall(r"(?<![\d,])\d+,\d+(?![\d,])", text)}


class Basis:
    """What a mark may rest on, and whether a value is found there."""

    def __init__(self, measurements: dict[str, dict], facts: dict[str, list[str]], cases: dict[str, list[str]],
                 outputs: dict[str, str]) -> None:
        self.measurements, self.facts, self.cases, self.outputs = measurements, facts, cases, outputs

    def output(self, locale: str, chapter: str, ref: str) -> str | None:
        chapter, _, stem = ref.rpartition("/") if "/" in ref else (chapter, "", ref)
        name = re.compile(rf"{'en_' if locale == 'en' else ''}{chapter.replace('-', '_')}_\d\d_{re.escape(stem)}\.py")
        return next((text for file, text in self.outputs.items() if name.fullmatch(file)), None)

    def problem(self, mark: Mark, number: float, decimals: int, block: Block) -> str | None:
        if mark.kind not in KINDS:
            return f"unknown kind {mark.kind!r}"
        if not mark.ref:
            return f"a {mark.kind} number without data-ref"
        found: set[float] = set()
        for ref in mark.ref.split():
            if mark.kind == "measured":
                name, _, key = ref.partition(":")
                results = self.measurements.get(name, {}).get("results")
                if results is None or (key and key not in results):
                    return f"no such measurement: {ref}"
                found |= {results[key]} if key else set(results.values())
            else:
                text = {"cited": lambda r: " ".join(self.facts[r]) if r in self.facts else None,
                        "required": lambda r: " ".join(self.cases[r]) if r in self.cases else None,
                        "computed": lambda r: self.output(block.locale, block.chapter, r)}[mark.kind](ref)
                if text is None:
                    return f"no such basis: {ref}"
                found |= numbers(text)
        if mark.kind == "measured":
            matches = any(abs(x - number) <= 0.5 * 10 ** -decimals + 1e-9 for x in found)
        else:
            matches = number in found
        return None if matches else f"{number:g} is not in {mark.ref}"


def check_block(block: Block, basis: Basis) -> list[str]:
    text, out, seen = block.prose(), [], set()
    performance = pattern(block.locale, PERFORMANCE[block.locale])
    patterns = [performance, pattern(block.locale, OTHER[block.locale])]
    if block.tag == "td":
        patterns.append(pattern(block.locale, None))
    for rx in patterns:
        for m in rx.finditer(text):
            if m.start() in seen:
                continue
            seen.add(m.start())
            mark = block.marks[m.start()]
            if mark is None:
                if rx is performance:
                    out.append(f"`{m[0]}` has no kind")
                continue
            number, decimals = value(m[0], block.locale)
            problem = basis.problem(mark, number, decimals, block)
            if problem:
                out.append(f"`{m[0]}`: {problem}")
    return out


def record_problems(record: dict, root: pathlib.Path) -> list[str]:
    """A measurement names its circumstances, and its results follow from its raw runs."""
    lacking = [f for f in FIELDS if not record.get(f)]
    if lacking:
        return [f"measurement {record.get('id')}: missing {', '.join(lacking)}"]
    script = root / record["script"]
    if not script.exists():
        return [f"measurement {record['id']}: no script {record['script']}"]
    spec = importlib.util.spec_from_file_location("measurement_script", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.summarise(record["raw"]) != record["results"]:
        return [f"measurement {record['id']}: the results do not follow from the raw runs"]
    return []


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")), None)
    page = pathlib.Path(args[0] if args else ROOT / "serving-advanced.html")
    out_dir = pathlib.Path(args[1] if len(args) > 1 else ROOT / "examples")
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "data" / "measurements").glob("*.json"))]
    anchors = json.loads((ROOT / "data" / "anchors.json").read_text(encoding="utf-8"))
    spec = json.loads((ROOT / "data" / "spec.json").read_text(encoding="utf-8"))
    basis = Basis({r["id"]: r for r in records}, {s["id"]: s.get("facts", []) for s in anchors["sources"]},
                  {k: c["facts"] for k, c in spec["cases"].items()},
                  json.loads((out_dir / "outputs.json").read_text(encoding="utf-8")))
    report = [f"- {p}" for r in records for p in record_problems(r, ROOT)]
    marked = 0
    for block in blocks(page.read_text(encoding="utf-8")):
        if only and block.chapter != only:
            continue
        marked += any(block.marks)
        report += [f"- {block.locale} {block.chapter}: {p} in «{' '.join(block.text.split())[:90]}»" for p in check_block(block, basis)]
    if not report:
        print(f"numbers: ok ({marked} marked blocks, {len(records)} measurements)")
        return 0
    print("## Numbers without a kind or without support in their basis\n")
    print("\n".join(report))
    return 14


if __name__ == "__main__":
    sys.exit(main())
