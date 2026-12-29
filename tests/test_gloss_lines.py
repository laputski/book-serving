"""Line references of the annotations: found by their anchors and guarded against staleness."""
import sys

import gloss_lines
import pytest

FIGURE = """<figure class="code"><pre><code>a = 1
b = {{"x": 2}}
</code></pre><div><span class="at" {anchor}>строка {number}</span><p>x</p></div></figure>"""


def run(tmp_path, monkeypatch, text, *options):
    page = tmp_path / "ch.html"
    page.write_text(text, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["gloss_lines", *options, str(page)])
    return gloss_lines.main(), page.read_text(encoding="utf-8")


@pytest.mark.parametrize("anchor", ['data-anchor="b ="', "data-anchor='{\"x\": 2}'", 'data-anchor="&quot;x&quot;"'])
def test_the_number_is_filled_in_for_both_kinds_of_quotes(tmp_path, monkeypatch, anchor):
    code, text = run(tmp_path, monkeypatch, FIGURE.format(anchor=anchor, number="?"))
    assert code == 0 and f"<span class=\"at\" {anchor}>строка 2</span>" in text


def test_a_correct_file_passes_the_check(tmp_path, monkeypatch):
    assert run(tmp_path, monkeypatch, FIGURE.format(anchor='data-anchor="b ="', number=2), "--check")[0] == 0


@pytest.mark.parametrize("anchor, number, expected", [
    ('data-anchor="b ="', "1", 16), ("data-anchor='b ='", "?", 16), ('data-anchor="c ="', "2", 1), ("", "?", 1)])
def test_bait_stale_missing_and_unknown_references(tmp_path, monkeypatch, anchor, number, expected):
    text = FIGURE.format(anchor=anchor, number=number)
    code, after = run(tmp_path, monkeypatch, text, "--check")
    assert code == expected and after == text
