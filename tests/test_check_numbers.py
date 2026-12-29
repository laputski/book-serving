"""Each rule about numbers fires on its bait and stays silent on a sound page."""
from __future__ import annotations

import json
import pathlib

import pytest
from blocks import blocks
from check_numbers import Basis, check_block, record_problems

MEASUREMENTS = {"m1": {"results": {"decode": 52.4, "kv-mib": 612.0}}}
FACTS = {"paper": ["only 20.4% - 38.2% of the memory", "1,234.5 tokens"]}
CASES = {"CF6": ["2 s", "48 000 обращений"]}
OUTPUTS = {"ch_1_02_model.py": "предел 18.7, всего 1234", "en_ch_1_02_model.py": "bound 18.7, total 1234"}


def run(body: str, loc: str = "ru") -> list[str]:
    page = f'<div class="locale" data-locale="{loc}"><section class="chapter" id="ch-1">{body}</section></div>'
    basis = Basis(MEASUREMENTS, FACTS, CASES, OUTPUTS)
    return [p for b in blocks(page) for p in check_block(b, basis)]


@pytest.mark.parametrize("body", [
    '<p>Скорость <data data-kind="measured" data-ref="m1:decode">52 токена/с</data>.</p>',
    '<p>Скорость <data data-kind="measured" data-ref="m1:decode">52,4 токена в секунду</data>.</p>',
    '<p data-kind="computed" data-ref="model">Предел 18,7 токена/с.</p>',
    '<p>Кэш занят на <data data-kind="cited" data-ref="paper">20,4 %</data>.</p>',
    '<p>Ответ за <data data-kind="required" data-ref="CF6">2 с</data>.</p>',
    '<div data-kind="computed" data-ref="model"><table><tr><th>Qwen3 8B</th><td>1 234</td></tr></table></div>',
    '<p>Глава 2 содержит 5 разделов, модель имеет 8 голов и 24 ГиБ памяти.</p>',
    '<p>Параметр <code>--timeout 30 s</code> задан.</p>',
])
def test_supported_numbers_pass(body):
    assert run(body) == []


@pytest.mark.parametrize(("body", "expected"), [
    ("<p>Скорость 52 токена/с.</p>", "has no kind"),
    ("<p>Первый токен через 800 мс.</p>", "has no kind"),
    ("<p>Память отдаёт 400 ГБ/с.</p>", "has no kind"),
    ('<p><data data-kind="measured" data-ref="m1:decode">53 токена/с</data></p>', "53 is not in"),
    ('<p><data data-kind="measured" data-ref="m9:decode">52 токена/с</data></p>', "no such measurement"),
    ('<p><data data-kind="measured">52 токена/с</data></p>', "without data-ref"),
    ('<p><data data-kind="guessed" data-ref="x">52 токена/с</data></p>', "unknown kind"),
    ('<p><data data-kind="computed" data-ref="model">18,8 токена/с</data></p>', "18.8 is not in"),
    ('<p><data data-kind="computed" data-ref="other">18,7 токена/с</data></p>', "no such basis"),
    ('<p><data data-kind="cited" data-ref="paper">21 %</data></p>', "21 is not in"),
    ('<div data-kind="computed" data-ref="model"><table><tr><td>1 235</td></tr></table></div>', "1235 is not in"),
])
def test_bait_unsupported_numbers(body, expected):
    report = run(body)
    assert len(report) == 1 and expected in report[0], report


def test_bait_in_english_and_in_a_diagram():
    assert run("<p>It decodes 52 tokens per second.</p>", "en")
    assert run('<p>It decodes <data data-kind="cited" data-ref="paper">1,234.5 tokens/s</data>.</p>', "en") == []
    assert run('<svg><text x="1">52 tokens/s</text></svg>', "en")


def record(tmp_path: pathlib.Path) -> dict:
    (tmp_path / "script.py").write_text("def summarise(raw):\n    return {'mean': sum(raw['q']) / len(raw['q'])}\n", encoding="utf-8")
    return {"id": "m1", "date": "2026-12-29", "model": [{"name": "x"}], "server": {"name": "s", "version": "1"}, "accelerator": "a",
            "os": "o", "config": "c", "load_profile": {"ru": "п", "en": "p"}, "script": "script.py", "raw": {"q": [1, 3]}, "results": {"mean": 2.0}}


def test_record_follows_from_raw_runs(tmp_path):
    assert record_problems(record(tmp_path), tmp_path) == []


@pytest.mark.parametrize(("change", "expected"), [
    ({"results": {"mean": 2.5}}, "do not follow"), ({"accelerator": ""}, "missing accelerator"), ({"script": "gone.py"}, "no script")])
def test_bait_record(tmp_path, change, expected):
    report = record_problems(json.loads(json.dumps(record(tmp_path) | change)), tmp_path)
    assert report and expected in report[0]
