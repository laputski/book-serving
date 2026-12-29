"""Наивная проверка: черновой токен принимается, если основная модель считает его самым вероятным."""
from fractions import Fraction as F

Distribution = dict[str, F]
TARGET: Distribution = {"утро": F(5, 10), "день": F(3, 10), "вечер": F(2, 10)}
DRAFT: Distribution = {"утро": F(7, 10), "день": F(2, 10), "вечер": F(1, 10)}


def naive_output(target: Distribution, draft: Distribution) -> Distribution:
    """Точное распределение токена на выходе: перебраны все черновые токены."""
    best = max(target, key=lambda token: target[token])
    output = dict.fromkeys(target, F(0))
    for proposed, chance in draft.items():
        if proposed == best:
            output[proposed] += chance                    # принят без оглядки на вероятность
        else:
            for token, p in target.items():               # отклонён, токен выбирает основная модель
                output[token] += chance * p
    return output


def show(label: str, distribution: Distribution) -> None:
    print(f"{label}: " + ", ".join(f"{token} {float(p):.0%}" for token, p in distribution.items()))


if __name__ == "__main__":
    show("основная модель", TARGET)
    show("черновая модель", DRAFT)
    result = naive_output(TARGET, DRAFT)
    show("наивная проверка", result)
    assert sum(result.values()) == 1 and result != TARGET
    greedy = {token: F(int(token == max(TARGET, key=lambda t: TARGET[t]))) for token in TARGET}
    assert naive_output(greedy, DRAFT) == greedy          # при жадном выборе ошибки нет
