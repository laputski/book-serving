"""The repository documents agree with the spec and the tools."""
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC = json.loads((ROOT / "data" / "spec.json").read_text(encoding="utf-8"))
COUNTS = {
    "chapters": sum(1 for c in SPEC["chapters"] if c["num"]),
    "appendices": len(SPEC["appendices"]),
    "diagrams": sum(c["diagrams"] for c in SPEC["chapters"]),
    "listings": sum(len(c["listings"]) for c in SPEC["chapters"]),
}
PATTERNS = {
    "README.md": {"chapters": r"(\d+) chapters", "appendices": r"(\d+) appendices",
                  "diagrams": r"(\d+) hand-drawn", "listings": r"(\d+) listings"},
    "README.ru.md": {"chapters": r"(\d+) глав", "appendices": r"(\d+) приложени",
                     "diagrams": r"(\d+) нарисованн", "listings": r"(\d+) листинг"},
}


def wrong_counts(text: str, patterns: dict[str, str]) -> list[str]:
    found = {k: re.search(p, text) for k, p in patterns.items()}
    return [k for k, m in found.items() if m is None or int(m[1]) != COUNTS[k]]


@pytest.mark.parametrize("name", PATTERNS)
def test_counts_match_the_spec(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert wrong_counts(text, PATTERNS[name]) == []


@pytest.mark.parametrize("name", PATTERNS)
def test_bait_wrong_count(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    broken = re.sub(PATTERNS[name]["listings"], lambda m: m[0].replace(m[1], "1"), text)
    assert wrong_counts(broken, PATTERNS[name]) == ["listings"]


@pytest.mark.parametrize("name", ["README.md", "README.ru.md", "CONTRIBUTING.md"])
def test_paths_named_in_the_documents_exist(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    paths = re.findall(r"`((?:tools|data|parts|tests|schemas|examples)/[\w./-]*)`", text)
    assert paths
    assert [p for p in paths if not (ROOT / p).exists()] == []
