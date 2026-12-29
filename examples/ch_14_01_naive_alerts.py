"""Пороговые оповещения за одни сутки Meridian: среднее TTFT и загрузка карты."""
from math import exp
from random import Random
from statistics import fmean, quantiles

CARDS, LIMIT_MS, BUDGET = 3, 200.0, 0.01
WINDOW_S = 300                        # оба правила смотрят на пять минут
DAY_RATE, NIGHT_RATE = 3.0, 0.01      # запросов/с днём и с 22 до 6 часов
MEDIAN_MS, SPREAD = 75.0, 0.37        # TTFT исправной карты, логнормальное
SLOWDOWN, FAULT = 2.2, range(10, 22)  # одна карта перегрета с 10 до 22 часов
SLOW_SHARE, SLOW_MS = 0.02, 1500.0    # редкие долгие запросы ночью
SERVICE_S = 0.38                      # время одного запроса на карте
CHECK_HOURS = (3,)                    # проверка качества на свободной карте


def night(hour: float) -> bool:
    return hour >= 22 or hour < 6


def requests(hour: float, rng: Random) -> list[tuple[int, float]]:
    """Запросы одного окна: номер карты и TTFT в миллисекундах."""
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
    """Доля времени, когда занята самая загруженная карта."""
    if int(hour) in CHECK_HOURS:
        return 1.0
    rate = (NIGHT_RATE if night(hour) else DAY_RATE) / CARDS
    return 1 - exp(-rate * SERVICE_S * (SLOWDOWN if int(hour) in FAULT else 1.0))


def pages(states: list[bool]) -> int:
    """Сколько раз правило начинало срабатывать."""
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
    print(f"запросов за сутки {len(everything)}, бюджет {allowed:.0f}")
    print(f"ночь: вызовов по среднему {night_pages}, "
          f"по загрузке {busy_pages}")
    print(f"ночь: опоздавших запросов {night_late}, "
          f"это {100 * night_late / allowed:.1f} % бюджета")

    fault = [(c, t) for w, h in zip(day, hours, strict=True) if int(h) in FAULT for c, t in w]
    times = [t for _, t in fault]
    late = sum(t > LIMIT_MS for t in times)
    day_pages = pages([r and int(h) in FAULT for r, h in zip(mean_rule, hours, strict=True)])
    healthy = [t for w, h in zip(day, hours, strict=True) if 6 <= h < 10 for _, t in w]
    print(f"среднее TTFT: исправные карты {fmean(healthy):.0f} мс, "
          f"при перегреве одной {fmean(times):.0f} мс")
    print(f"загрузка перегретой карты {100 * utilisation(12):.0f} %")
    print(f"перегрев: опоздало {late}, доля {100 * late / len(times):.1f} %, "
          f"бюджетов за сутки {late / allowed:.1f}, вызовов {day_pages}")
    by_card = [p99([t for c, t in fault if c == card]) for card in range(CARDS)]
    print("p99 по картам:", ", ".join(f"{v:.0f}" for v in by_card), "мс")
    print(f"среднее из трёх p99: {fmean(by_card):.0f} мс, "
          f"p99 всех запросов: {p99(times):.0f} мс")
    shares = [100 * sum(t <= bound for t in healthy) / len(healthy) for bound in (100, 200, 250)]
    print(f"исправные карты: не дольше 100, 200, 250 мс: "
          f"{shares[0]:.1f} %, {shares[1]:.1f} %, {shares[2]:.2f} %")
    assert night_pages >= 3 and busy_pages == 1 and day_pages == 0
    assert night_late < 0.02 * allowed < late
    assert fmean(times) < LIMIT_MS and utilisation(12) < 0.9
    assert fmean(by_card) < 0.9 * p99(times)
