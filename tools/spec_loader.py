"""The book's specification: data/spec.json."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC = ROOT / "data" / "spec.json"
PAGE = ROOT / "serving-advanced.html"


def load(path: pathlib.Path = SPEC) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
