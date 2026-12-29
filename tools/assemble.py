#!/usr/bin/env python3
"""Fill the placeholders of the assembled page.

Reads the page on stdin and writes it to stdout. The placeholders are:
  {{SOURCES_CHECKED_AT}}  the date of data/sources_meta.json
  {{CALCULATOR_CORE}}     parts/calculator-core.js, the formulas of the calculator
  {{CALCULATOR_MODELS}}   data/models.json as compact JSON
  {{MEASUREMENTS}}        the register of data/measurements/, one entry per file
  {{FAVICON_SVG}}, {{FAVICON_PNG}}  the icons of assets/ as data: addresses
  {{DIA}}                 the number of a diagram, continuous inside each locale
The prose of both locales also gets its no-break spaces (tools/no_break.py).
The output depends on the files of the repository only, so two builds of one
tree are identical byte for byte.
"""
from __future__ import annotations

import base64
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from measurement_register import register  # noqa: E402
from no_break import no_break  # noqa: E402
from number_figures import number, split_locales  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def script_json(value: object) -> str:
    """JSON that is safe inside a <script> element."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).replace("</", "<\\/")


def data_address(path: pathlib.Path, media: str) -> str:
    return f"data:{media};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def assemble(text: str, root: pathlib.Path = ROOT) -> str:
    def load(name: str) -> dict:
        return json.loads((root / "data" / name).read_text(encoding="utf-8"))
    text = text.replace("{{SOURCES_CHECKED_AT}}", load("sources_meta.json")["checked_at"])
    text = text.replace("{{FAVICON_SVG}}", data_address(root / "assets" / "favicon.svg", "image/svg+xml"))
    text = text.replace("{{FAVICON_PNG}}", data_address(root / "assets" / "favicon.png", "image/png"))
    text = text.replace("{{CALCULATOR_CORE}}", (root / "parts" / "calculator-core.js").read_text(encoding="utf-8").strip())
    text = text.replace("{{CALCULATOR_MODELS}}", script_json(load("models.json")["models"]))
    pieces = split_locales(text)
    for i, loc in enumerate(("ru", "en"), 1):
        if i < len(pieces):
            pieces[i] = pieces[i].replace("{{MEASUREMENTS}}", register(root / "data" / "measurements", loc))
    return number("".join([pieces[0], *map(no_break, pieces[1:])]))


if __name__ == "__main__":
    sys.stdout.write(assemble(sys.stdin.read()))
