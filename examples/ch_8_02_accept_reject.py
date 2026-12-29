"""Правило приёма черновых токенов и точная проверка распределения ответа."""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product

Distribution = dict[str, F]
Text = tuple[str, ...]
WORDS = ("утро", "день", "вечер")


def distribution(*tenths: int) -> Distribution:
    return {word: F(n, 10) for word, n in zip(WORDS, tenths, strict=True)}


# Вероятности следующего слова зависят от предыдущего. Первая строка относится к началу ответа.
TARGET = {"": distribution(5, 3, 2), WORDS[0]: distribution(1, 6, 3), WORDS[1]: distribution(4, 2, 4), WORDS[2]: distribution(3, 3, 4)}
DRAFT = {"": distribution(7, 2, 1), WORDS[0]: distribution(2, 5, 3), WORDS[1]: distribution(8, 1, 1), WORDS[2]: distribution(0, 5, 5)}


def last(text: Text) -> str:
    return text[-1] if text else ""


def acceptance(p: Distribution, q: Distribution, token: str) -> F:
    return min(F(1), p[token] / q[token])


def residual(p: Distribution, q: Distribution) -> Distribution:
    """Из этого распределения берётся токен взамен отклонённого."""
    positive = {word: max(F(0), p[word] - q[word]) for word in WORDS}
    total = sum(positive.values())
    return {word: value / total for word, value in positive.items()} if total else p


def one_token(p: Distribution, q: Distribution, replacement: Distribution) -> Distribution:
    output = dict.fromkeys(WORDS, F(0))
    for proposed in WORDS:
        if q[proposed]:
            accepted = acceptance(p, q, proposed)
            output[proposed] += q[proposed] * accepted
            for word in WORDS:
                output[word] += q[proposed] * (1 - accepted) * replacement[word]
    return output


def add(outcomes: dict[Text, F], more: dict[Text, F], weight: F) -> None:
    for text, chance in more.items():
        outcomes[text] = outcomes.get(text, F(0)) + weight * chance


def one_round(text: Text, depth: int) -> dict[Text, F]:
    """Все исходы одного прохода основной модели с их вероятностями."""
    p, q = TARGET[last(text)], DRAFT[last(text)]
    if depth == 0:                                        # весь черновик принят: ещё один токен даёт основная модель
        return {(*text, word): p[word] for word in WORDS}
    outcomes: dict[Text, F] = {}
    for word in WORDS:
        if q[word]:
            accepted = acceptance(p, q, word)
            add(outcomes, one_round((*text, word), depth - 1), q[word] * accepted)
            add(outcomes, {(*text, other): chance for other, chance in residual(p, q).items()}, q[word] * (1 - accepted))
    return outcomes


def speculative(text: Text, length: int, depth: int) -> dict[Text, F]:
    """Распределение первых length слов ответа."""
    if len(text) >= length:
        return {text[:length]: F(1)}
    outcomes: dict[Text, F] = {}
    for longer, chance in one_round(text, depth).items():
        add(outcomes, speculative(longer, length, depth), chance)
    return outcomes


def ordinary(text: Text) -> F:
    """Вероятность того же ответа при обычном декодировании."""
    chance = F(1)
    for i, word in enumerate(text):
        chance *= TARGET[last(text[:i])][word]
    return chance


def show(label: str, values: Distribution) -> None:
    print(f"{label}: " + ", ".join(f"{word} {float(value):.0%}" for word, value in values.items()))


if __name__ == "__main__":
    p, q = TARGET[""], DRAFT[""]
    show("вероятность приёма", {word: acceptance(p, q, word) for word in WORDS})
    print(f"принимается в среднем {float(sum(min(p[w], q[w]) for w in WORDS)):.0%}")
    show("распределение для замены", residual(p, q))
    show("на выходе", one_token(p, q, residual(p, q)))
    show("замена прямо из основной модели", one_token(p, q, p))
    assert one_token(p, q, residual(p, q)) == p != one_token(p, q, p)
    for depth in (1, 2, 3):
        found = speculative((), length=4, depth=depth)
        assert all(found.get(text, F(0)) == ordinary(text) for text in product(WORDS, repeat=4))
        assert sum(found.values()) == 1
        print(f"глубина {depth}: {len(WORDS) ** 4} ответ из четырёх слов, все вероятности совпали")
