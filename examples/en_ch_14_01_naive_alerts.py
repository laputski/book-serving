"""Threshold alerts over one day at Meridian: the mean TTFT and card utilisation."""
from math import exp
from random import Random
from statistics import fmean, quantiles

CARDS, LIMIT_MS, BUDGET = 3, 200.0, 0.01
WINDOW_S = 300                        # both rules look at five minutes
DAY_RATE, NIGHT_RATE = 3.0, 0.01      # requests/s by day and from 22:00 to 06:00
MEDIAN_MS, SPREAD = 75.0, 0.37        # TTFT of a healthy card, log-normal
SLOWDOWN, FAULT = 2.2, range(10, 22)  # one card overheats from 10:00 to 22:00
SLOW_SHARE, SLOW_MS = 0.02, 1500.0    # rare slow requests at night
SERVICE_S = 0.38                      # time of one request on a card
CHECK_HOURS = (3,)                    # quality check on an idle card


def night(hour: float) -> bool:
    return hour >= 22 or hour < 6


def requests(hour: float, rng: Random) -> list[tuple[int, float]]:
    """Requests of one window: the card and the TTFT in milliseconds."""
    result = []
    for _ in range(round(WINDOW_S * (NIGHT_RATE if night(hour) else DAY_RATE))):
        card = rng.randrange(CARDS)
        ttft = MEDIAN_MS * exp(rng.gauss(0, SPREAD))
        if card == 0 and int(hour) in FAULT:
            ttft *= SLOWDOWN
        if night(hour) and rng.random() < SLOW_SHARE:
            ttft = SLOW_MS
        result.append((card, ttft))
    return result


def utilisation(hour: float) -> float:
    """Share of time in which the busiest card is occupied."""
    if int(hour) in CHECK_HOURS:
        return 1.0
    rate = (NIGHT_RATE if night(hour) else DAY_RATE) / CARDS
    return 1 - exp(-rate * SERVICE_S * (SLOWDOWN if int(hour) in FAULT else 1.0))


def pages(states: list[bool]) -> int:
    """How many times a rule started to fire."""
    return sum(now and not before for before, now in zip([False, *states], states, strict=False))


def p99(values: list[float]) -> float:
    return quantiles(values, n=100)[98]


if __name__ == "__main__":
    rng = Random(14)
    hours = [w * WINDOW_S / 3600 for w in range(86_400 // WINDOW_S)]
    day = [requests(h, rng) for h in hours]
    mean_rule = [bool(w) and fmean(t for _, t in w) > LIMIT_MS for w in day]
    busy_rule = [utilisation(h) > 0.9 for h in hours]
    at_night = [night(h) for h in hours]
    everything = [t for w in day for _, t in w]
    allowed = BUDGET * len(everything)
    night_late = sum(t > LIMIT_MS for w, n in zip(day, at_night, strict=True) if n for _, t in w)
    night_pages = pages([r and n for r, n in zip(mean_rule, at_night, strict=True)])
    busy_pages = pages(busy_rule)
    print(f"requests a day {len(everything)}, budget {allowed:.0f}")
    print(f"night: pages from the mean {night_pages}, "
          f"from utilisation {busy_pages}")
    print(f"night: late requests {night_late}, "
          f"that is {100 * night_late / allowed:.1f} % of the budget")

    fault = [(c, t) for w, h in zip(day, hours, strict=True) if int(h) in FAULT for c, t in w]
    times = [t for _, t in fault]
    late = sum(t > LIMIT_MS for t in times)
    day_pages = pages([r and int(h) in FAULT for r, h in zip(mean_rule, hours, strict=True)])
    healthy = [t for w, h in zip(day, hours, strict=True) if 6 <= h < 10 for _, t in w]
    print(f"mean TTFT: healthy cards {fmean(healthy):.0f} ms, "
          f"with one overheated {fmean(times):.0f} ms")
    print(f"utilisation of the overheated card {100 * utilisation(12):.0f} %")
    print(f"overheating: late {late}, share {100 * late / len(times):.1f} %, "
          f"daily budgets spent {late / allowed:.1f}, pages {day_pages}")
    by_card = [p99([t for c, t in fault if c == card]) for card in range(CARDS)]
    print("p99 by card:", ", ".join(f"{v:.0f}" for v in by_card), "ms")
    print(f"mean of the three p99: {fmean(by_card):.0f} ms, "
          f"p99 of all requests: {p99(times):.0f} ms")
    shares = [100 * sum(t <= bound for t in healthy) / len(healthy) for bound in (100, 200, 250)]
    print(f"healthy cards: within 100, 200, 250 ms: "
          f"{shares[0]:.1f} %, {shares[1]:.1f} %, {shares[2]:.2f} %")
    assert night_pages >= 3 and busy_pages == 1 and day_pages == 0
    assert night_late < 0.02 * allowed < late
    assert fmean(times) < LIMIT_MS and utilisation(12) < 0.9
    assert fmean(by_card) < 0.9 * p99(times)
