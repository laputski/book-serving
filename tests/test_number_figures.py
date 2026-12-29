from __future__ import annotations

from number_figures import number, split_locales

PAGE = 'head{{DIA}}<div class="locale" data-locale="ru">{{DIA}} {{DIA}}</div><div class="locale" data-locale="en">{{DIA}} {{DIA}}</div>'


def test_numbering_restarts_in_every_locale():
    assert number(PAGE).endswith('"ru">1 2</div><div class="locale" data-locale="en">1 2</div>')


def test_text_before_the_first_locale_is_untouched():
    assert number(PAGE).startswith("head{{DIA}}")


def test_split_is_lossless():
    assert "".join(split_locales(PAGE)) == PAGE and len(split_locales(PAGE)) == 3
