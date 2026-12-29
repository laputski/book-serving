"""The vocabulary guard fires on forbidden variants and on unexplained abbreviations."""
from __future__ import annotations

import json

import pytest
from check_terms import check
from conftest import ROOT

TERMS = json.loads((ROOT / "data" / "terms.json").read_text(encoding="utf-8"))


def run(body: str, loc: str = "ru") -> list[str]:
    return check(f'<div class="locale" data-locale="{loc}"><section class="chapter" id="ch-1">{body}</section></div>', TERMS)


@pytest.mark.parametrize(("loc", "body"), [
    ("ru", "<p>Время до первого токена (time to first token, TTFT) растёт. TTFT измеряют.</p>"),
    ("ru", "<h3>Предел TTFT</h3><p>TTFT (время до первого токена) растёт.</p>"),
    ("ru", "<p>Число <code>TTFT</code> и API по HTTP.</p>"),
    ("ru", '<p>Верно.<a class="src" href="https://x">Инференс, TPOT</a></p>'),
    ("en", "<p>The time to first token (TTFT) grows, and TTFT is measured.</p>"),
    ("en", "<p>The KV cache (key-value cache) of 24 GB grows.</p>"),
])
def test_sound_text_passes(loc, body):
    assert run(body, loc) == []


@pytest.mark.parametrize(("loc", "body", "expected"), [
    ("ru", "<p>Инференс идёт быстро.</p>", "исполнение модели"),
    ("ru", '<svg><text x="1">кеш</text></svg>', "кэш"),
    ("ru", '<figure><g data-caption="Роутер выбирает"></g></figure>', "маршрутизатор"),
    ("ru", "<p>TTFT растёт.</p>", "TTFT is not expanded"),
    ("ru", "<p>Модель MoE больше.</p>", "MoE is not expanded"),
    ("en", "<p>TTFT grows.</p>", "TTFT is not expanded"),
    ("en", "<p>TTFT grows with the load (see below).</p>", "TTFT is not expanded"),
    ("en", "<p>The QQZ grows.</p>", "unknown abbreviation QQZ"),
    ("en", "<p>We leverage it.</p>", "use «use»"),
])
def test_bait(loc, body, expected):
    report = run(body, loc)
    assert len(report) == 1 and expected in report[0], report


def test_bait_each_chapter_expands_anew():
    body = "<p>Время (TTFT) растёт.</p></section><section class='chapter' id='ch-2'><p>TTFT растёт.</p>"
    assert ["ch-2" in line for line in run(body)] == [True]


def test_an_unwritten_place_is_left_to_the_isomorphism_check():
    assert run("<p>TODO-BOOK: результат.</p>") == []
    assert run("<p>Результат TODO.</p>") != []
