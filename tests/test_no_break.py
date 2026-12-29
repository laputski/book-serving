"""Numbers stay on one line with their units, and code stays as written."""
import re

import pytest
from no_break import NBSP, no_break


@pytest.mark.parametrize("text", [
    "даёт 1 870 токенов", "около 7 % при", "всего 48 000 обращений", "за 2 с в", "по 144 КиБ на", "19 Гбит/с",
    "при α = 0,7", "в разделе 1.4", "see Section 1.4", "takes 9.4 ms", "at 300 GB/s", "242 trillion operations",
])
def test_bait_a_number_torn_from_its_unit(text):
    assert re.search(r"\d [\d%А-Яа-яA-Za-z]|= \d|[а-яn] \d", text)
    joined = no_break(text)
    assert joined.replace(NBSP, " ") == text and NBSP in joined


def test_every_space_of_a_long_number_is_kept():
    assert no_break("1 234 567 токенов") == NBSP.join(("1", "234", "567", "токенов"))


@pytest.mark.parametrize("text", [
    "<pre>x = 1 000 %</pre>", "<code>sleep 5 s</code>", '<a href="x" title="7 % 1 000">текст</a>', "<svg><text>7 %</text></svg>",
    "48 bigger cards", "при 64 запросах", "в 3 случаях", "in 2 steps", "k + 1 раз",
])
def test_code_attributes_and_ordinary_words_stay(text):
    assert no_break(text) == text


def test_bait_a_table_cell_may_wrap_before_its_unit():
    joined = no_break("<table><td>1 341 токенов</td></table> 7 %")
    assert joined == f"<table><td>1{NBSP}341 токенов</td></table> 7{NBSP}%"


def test_the_build_applies_the_rule():
    from assemble import assemble
    assert f"7{NBSP}%" in assemble('<div class="locale"><p>около 7 % при</p></div>')
