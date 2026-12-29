"""The acceptance rule for draft tokens and an exact check of the output distribution."""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product

Distribution = dict[str, F]
Text = tuple[str, ...]
WORDS = ("morning", "afternoon", "evening")


def distribution(*tenths: int) -> Distribution:
    return {word: F(n, 10) for word, n in zip(WORDS, tenths, strict=True)}


# The next word depends on the previous one. The first row is for the start of the answer.
TARGET = {"": distribution(5, 3, 2), WORDS[0]: distribution(1, 6, 3), WORDS[1]: distribution(4, 2, 4), WORDS[2]: distribution(3, 3, 4)}
DRAFT = {"": distribution(7, 2, 1), WORDS[0]: distribution(2, 5, 3), WORDS[1]: distribution(8, 1, 1), WORDS[2]: distribution(0, 5, 5)}


def last(text: Text) -> str:
    return text[-1] if text else ""


def acceptance(p: Distribution, q: Distribution, token: str) -> F:
    return min(F(1), p[token] / q[token])


def residual(p: Distribution, q: Distribution) -> Distribution:
    """A rejected token is replaced by a draw from this distribution."""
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
    """Every outcome of one pass of the target model with its probability."""
    p, q = TARGET[last(text)], DRAFT[last(text)]
    if depth == 0:                                        # the whole draft is accepted: the target model adds a token
        return {(*text, word): p[word] for word in WORDS}
    outcomes: dict[Text, F] = {}
    for word in WORDS:
        if q[word]:
            accepted = acceptance(p, q, word)
            add(outcomes, one_round((*text, word), depth - 1), q[word] * accepted)
            add(outcomes, {(*text, other): chance for other, chance in residual(p, q).items()}, q[word] * (1 - accepted))
    return outcomes


def speculative(text: Text, length: int, depth: int) -> dict[Text, F]:
    """The distribution of the first length words of the answer."""
    if len(text) >= length:
        return {text[:length]: F(1)}
    outcomes: dict[Text, F] = {}
    for longer, chance in one_round(text, depth).items():
        add(outcomes, speculative(longer, length, depth), chance)
    return outcomes


def ordinary(text: Text) -> F:
    """The probability of the same answer in ordinary decoding."""
    chance = F(1)
    for i, word in enumerate(text):
        chance *= TARGET[last(text[:i])][word]
    return chance


def show(label: str, values: Distribution) -> None:
    print(f"{label}: " + ", ".join(f"{word} {float(value):.0%}" for word, value in values.items()))


if __name__ == "__main__":
    p, q = TARGET[""], DRAFT[""]
    show("acceptance probability", {word: acceptance(p, q, word) for word in WORDS})
    print(f"accepted on average {float(sum(min(p[w], q[w]) for w in WORDS)):.0%}")
    show("replacement distribution", residual(p, q))
    show("output", one_token(p, q, residual(p, q)))
    show("replacement straight from the target", one_token(p, q, p))
    assert one_token(p, q, residual(p, q)) == p != one_token(p, q, p)
    for depth in (1, 2, 3):
        found = speculative((), length=4, depth=depth)
        assert all(found.get(text, F(0)) == ordinary(text) for text in product(WORDS, repeat=4))
        assert sum(found.values()) == 1
        print(f"depth {depth}: {len(WORDS) ** 4} answers of four words, every probability agrees")
