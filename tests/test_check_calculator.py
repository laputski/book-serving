"""The calculator of the page and the listing of chapter 2 cannot diverge."""
from __future__ import annotations

import html
import json
import re

import pytest
from check_calculator import CORE, PUBLISHED, check, listing
from conftest import ROOT

SOURCE = CORE.read_text(encoding="utf-8")
MODELS = json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))["models"]


@pytest.fixture
def variants(tmp_path):
    chapter = (ROOT / "parts" / "en" / "11-ch-02.html").read_text(encoding="utf-8")
    code = re.search(r"attention_variants\.py</span>.*?<code>(.*?)</code>", chapter, re.S)
    assert code is not None
    (tmp_path / "ch_2_03_attention_variants.py").write_text(html.unescape(code[1]), encoding="utf-8")
    return listing(tmp_path, "attention_variants")


def test_page_and_listing_agree(variants):
    assert check(SOURCE, MODELS, variants) == []
    assert set(PUBLISHED) <= {m["id"] for m in MODELS}


def test_bait_a_window_ignored_on_the_page(variants):
    broken = SOURCE.replace("Math.min(", "Math.max(", 1)
    assert broken != SOURCE
    assert any("sequence" in line for line in check(broken, MODELS, variants))


def test_bait_a_changed_model(variants):
    model = json.loads(json.dumps(MODELS[0]))
    model["config"]["num_key_value_heads"] *= 2
    assert any("published" in line for line in check(SOURCE, [model], variants))
