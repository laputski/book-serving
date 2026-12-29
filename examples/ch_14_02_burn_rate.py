"""Оповещения по скорости расхода бюджета ошибок: два окна, несколько порогов."""
from math import comb, floor
from random import Random

BUDGET = 0.01                       # 99 % запросов соблюдают оба предела
PERIOD_H = 30 * 24                  # период целевого уровня, часов
# длинное окно и короткое окно в часах, доля бюджета к моменту вызова
RULES = ((1, 1 / 12, 0.02), (6, 0.5, 0.05), (72, 6, 0.10))


def factor(long_h: float, spent: float, period_h: float = PERIOD_H) -> float:
    """Скорость, при которой за окно уходит заданная доля бюджета."""
    return spent * period_h / long_h


def detection(bad: float) -> tuple[float, float] | None:
    """Часы до первого вызова и потраченная доля бюджета."""
    times = [long_h * factor(long_h, spent) * BUDGET / bad
             for long_h, _, spent in RULES if bad > factor(long_h, spent) * BUDGET]
    return (min(times), bad * min(times) / (BUDGET * PERIOD_H)) if times else None


def tail(n: int, p: float, k: int) -> float:
    """Вероятность не менее k плохих запросов из n."""
    return max(0.0, 1 - sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k)))


def to_page(per_hour: int) -> int:
    """Сколько плохих запросов за час превышают порог первого правила."""
    return floor(factor(1, 0.02) * BUDGET * per_hour) + 1


def simulate(rng: Random) -> tuple[int, int]:
    """Ложные вызовы за 30 исправных суток: порог 1 % и правило с двумя окнами."""
    total, bad = [0], [0]           # накопленные суммы по пятиминуткам
    naive = pages = 0
    was_naive = was_page = False
    for step in range(PERIOD_H * 12):
        dark = not 6 <= step / 12 % 24 < 22
        n, p = (3, 0.02) if dark else (900, 0.004)
        total.append(total[-1] + n)
        bad.append(bad[-1] + rng.binomialvariate(n, p))

        def burn(hours: float) -> float:
            back = max(0, len(total) - 1 - round(hours * 12))
            return (bad[-1] - bad[back]) / (total[-1] - total[back]) / BUDGET

        now_naive = burn(1 / 12) > 1
        now_page = any(min(burn(long_h), burn(short_h)) > factor(long_h, spent)
                       for long_h, short_h, spent in RULES[:2])
        naive += now_naive and not was_naive
        pages += now_page and not was_page
        was_naive, was_page = now_naive, now_page
    return naive, pages


if __name__ == "__main__":
    for period_h in (PERIOD_H, 7 * 24):
        print(f"период {period_h // 24} сут., пороги:",
              ", ".join(f"{factor(w, s, period_h):.2f}" for w, _, s in RULES))
    print(f"период 7 суток, порог 14,4: за час "
          f"{100 * 14.4 / (7 * 24):.1f} % бюджета")
    print("плохих, %  до вызова, мин  до вызова, ч  бюджет, %")
    for share in (1.0, 1 / 3, 0.10, 0.02):
        found = detection(share)
        assert found is not None
        print(f"{100 * share:8.0f} {60 * found[0]:14.1f} {found[0]:13.1f} {100 * found[1]:10.0f}")
    assert detection(0.009) is None

    naive_pages, burn_pages = simulate(Random(14))
    print(f"30 исправных суток: порог 1 % {naive_pages}, "
          f"два окна {burn_pages}")
    print(f"днём для вызова за час нужно плохих: {to_page(10_800)}")
    print("ночь: запросов в час, плохих для вызова, ложных за 30 ночей")
    for per_hour in (10, 36, 360):
        false = 30 * 8 * tail(per_hour, 0.02, to_page(per_hour))
        print(f"{per_hour:6d} {to_page(per_hour):5d} {false:6.1f}")
    print(f"искусственный запрос раз в 10 с: {3600 // 10} в час")
    assert round(10 * factor(1, 0.02)) == 144 and round(factor(6, 0.05)) == 6
    assert naive_pages > 100 and burn_pages == 0
