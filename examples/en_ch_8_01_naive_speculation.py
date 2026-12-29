"""Naive check: a draft token is accepted when the target model considers it the most likely."""
from fractions import Fraction as F

Distribution = dict[str, F]
TARGET: Distribution = {"morning": F(5, 10), "afternoon": F(3, 10), "evening": F(2, 10)}
DRAFT: Distribution = {"morning": F(7, 10), "afternoon": F(2, 10), "evening": F(1, 10)}


def naive_output(target: Distribution, draft: Distribution) -> Distribution:
    """The exact distribution of the output token: every draft token is enumerated."""
    best = max(target, key=lambda token: target[token])
    output = dict.fromkeys(target, F(0))
    for proposed, chance in draft.items():
        if proposed == best:
            output[proposed] += chance                    # accepted whatever its probability
        else:
            for token, p in target.items():               # rejected, the target model picks the token
                output[token] += chance * p
    return output


def show(label: str, distribution: Distribution) -> None:
    print(f"{label}: " + ", ".join(f"{token} {float(p):.0%}" for token, p in distribution.items()))


if __name__ == "__main__":
    show("target model", TARGET)
    show("draft model", DRAFT)
    result = naive_output(TARGET, DRAFT)
    show("naive check", result)
    assert sum(result.values()) == 1 and result != TARGET
    greedy = {token: F(int(token == max(TARGET, key=lambda t: TARGET[t]))) for token in TARGET}
    assert naive_output(greedy, DRAFT) == greedy          # with greedy selection there is no error
