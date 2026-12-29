"""Alerts on the burn rate of the error budget: two windows, several thresholds."""
from math import comb, floor
from random import Random

BUDGET = 0.01                       # 99% of requests meet both limits
PERIOD_H = 30 * 24                  # period of the objective, hours
# long and short window in hours, share of the budget spent by the alert
RULES = ((1, 1 / 12, 0.02), (6, 0.5, 0.05), (72, 6, 0.10))


def factor(long_h: float, spent: float, period_h: float = PERIOD_H) -> float:
    """The burn rate that spends this share of the budget in one window."""
    return spent * period_h / long_h


def detection(bad: float) -> tuple[float, float] | None:
    """Hours to the first alert and the share of the budget spent."""
    times = [long_h * factor(long_h, spent) * BUDGET / bad
             for long_h, _, spent in RULES if bad > factor(long_h, spent) * BUDGET]
    return (min(times), bad * min(times) / (BUDGET * PERIOD_H)) if times else None


def tail(n: int, p: float, k: int) -> float:
    """Probability of at least k bad requests out of n."""
    return max(0.0, 1 - sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k)))


def to_page(per_hour: int) -> int:
    """Bad requests in an hour that exceed the first factor."""
    return floor(factor(1, 0.02) * BUDGET * per_hour) + 1


def simulate(rng: Random) -> tuple[int, int]:
    """False pages in 30 healthy days: a 1% threshold and the two-window rule."""
    total, bad = [0], [0]           # running sums over five-minute steps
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
        print(f"period {period_h // 24} days, factors:",
              ", ".join(f"{factor(w, s, period_h):.2f}" for w, _, s in RULES))
    print(f"period 7 days, factor 14.4: in an hour "
          f"{100 * 14.4 / (7 * 24):.1f} % of the budget")
    print("bad, %  to alert, min  to alert, h  budget, %")
    for share in (1.0, 1 / 3, 0.10, 0.02):
        found = detection(share)
        assert found is not None
        print(f"{100 * share:8.0f} {60 * found[0]:14.1f} {found[0]:13.1f} {100 * found[1]:10.0f}")
    assert detection(0.009) is None

    naive_pages, burn_pages = simulate(Random(14))
    print(f"30 healthy days: 1% threshold {naive_pages}, "
          f"two windows {burn_pages}")
    print(f"by day a page needs in an hour, bad: {to_page(10_800)}")
    print("night: requests an hour, bad to page, false in 30 nights")
    for per_hour in (10, 36, 360):
        false = 30 * 8 * tail(per_hour, 0.02, to_page(per_hour))
        print(f"{per_hour:6d} {to_page(per_hour):5d} {false:6.1f}")
    print(f"one synthetic request every 10 s: {3600 // 10} an hour")
    assert round(10 * factor(1, 0.02)) == 144 and round(factor(6, 0.05)) == 6
    assert naive_pages > 100 and burn_pages == 0
