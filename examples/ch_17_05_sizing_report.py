import math
from itertools import combinations

# имя: значение, нижняя и верхняя границы, основание
INPUTS: dict[str, tuple[float, float, float, str]] = {
    "документов в сутки": (159_840, 79_920, 319_680, "допущение"),
    "пиковая частота, док./с": (6.6, 3.7, 6.6, "допущение"),
    "скорость к расчётной": (1.0, 0.5, 1.0, "расчёт, глава 6"),
    "цена карты, $": (4_367, 4_367, 5_560, "прайс-лист"),
    "цена сервера, $": (14_404, 14_404, 21_208, "прайс-лист"),
    "срок амортизации, лет": (4, 3, 6, "допущение"),
    "ремонт, доля в год": (0.05, 0.0, 0.1, "допущение"),
    "место в стойке, $/мес": (100, 50, 200, "допущение"),
    "электричество, евро/кВт·ч": (0.18, 0.0928, 0.2666, "Евростат"),
    "PUE": (1.52, 1.36, 1.52, "опрос"),
    "часов работы в месяц": (40, 20, 80, "допущение"),
    "час работы, евро": (48.2, 30.6, 58.5, "Евростат"),
}
LIMIT, CEILING, SERVICE, EURO = 8.0, 2.0, (0.0209, 0.0324), 1.0677     # секунд, центов, центов, долларов за евро
FIXED, EACH = 120 * 0.0273, 1.5 * 0.0613 + 120 * 0.00165   # секунд на документ и на каждое занятое место


def replica(speed: float) -> tuple[int, float]:
    """Сколько мест укладывается в предел времени и сколько документов/с даёт карта."""
    places = min(10, int((LIMIT * speed - FIXED) / EACH))
    return places, speed * places / (FIXED + EACH * places)


def fleet(x: list[float]) -> tuple[int, int]:
    """Рабочие карты и серверы с учётом одной запасной карты."""
    working = math.ceil(x[0] / INPUTS_BASE[0] * x[1] / (0.85 * replica(x[2])[1]))
    return working, math.ceil((working + 1) / 4)


def cents(x: list[float]) -> float:
    working, servers = fleet(x)
    n = working + 1
    purchase = n * x[3] + servers * x[4]
    energy = (servers * 300 + n * 72) / 0.9 * 8.76 * x[9] * x[8] * EURO
    year = purchase * (1 / x[5] + x[6]) + energy + 24 * servers * x[7] + 12 * x[10] * x[11] * EURO
    return 100 * year / 365 / x[0]


INPUTS_BASE = [value for value, *_ in INPUTS.values()]

if __name__ == "__main__":
    base, (working, servers) = cents(INPUTS_BASE), fleet(INPUTS_BASE)
    print("1. Допущения")
    for name, (value, low, high, basis) in INPUTS.items():
        print(f"   {name}: {value:,g} ({low:,g} ... {high:,g}), {basis}")
    print(f"2. Карты: {working} на пик и 1 запасная, серверов {servers}")
    print(f"3. Документ: {base:.3f} цента, потолок {CEILING:g}, запас в {CEILING / base:.0f} раза; "
          f"сервис {SERVICE[0]:.3f} ... {SERVICE[1]:.3f}")
    print("4. Чувствительность")
    rows = []
    for i, (name, bounds) in enumerate(INPUTS.items()):
        ends = [cents([*INPUTS_BASE[:i], end, *INPUTS_BASE[i + 1:]]) for end in bounds[1:3]]
        rows.append((max(*ends, base) - min(*ends, base), name, ends))
    for spread, name, ends in sorted(rows, reverse=True):
        print(f"   {name}: {ends[0]:.3f} ... {ends[1]:.3f}, размах {spread:.3f}")
    choices = [[end for _, end in sorted((cents([*INPUTS_BASE[:i], e, *INPUTS_BASE[i + 1:]]), e) for e in bounds[:3])]
               for i, bounds in enumerate(INPUTS.values())]
    best, worst = cents([c[0] for c in choices]), cents([c[-1] for c in choices])
    print(f"   всё в пользу своих карт {best:.3f}, всё против {worst:.3f} цента")
    for rate in SERVICE:
        needed = next(k for k in range(13) if any(
            cents([c[0] if i in some else INPUTS_BASE[i] for i, c in enumerate(choices)]) < rate for some in combinations(range(12), k)))
        print(f"   дешевле {rate:.3f}: нужно выгодных параметров {needed} из 12")
    print("5. Не проверено")
    print(f"   скорость: ниже {(FIXED + 10 * EACH) / LIMIT:.0%} расчётной десять мест не укладываются в {LIMIT:g} с")
    for speed in (0.8, 0.5):
        x = [*INPUTS_BASE[:2], speed, *INPUTS_BASE[3:]]
        print(f"   {speed:.0%}: мест {replica(speed)[0]}, карт {fleet(x)[0] + 1}, центов {cents(x):.3f}, "
              f"обработка {(FIXED + EACH * replica(speed)[0]) / speed:.1f} с")
    print(f"   50%, один документ: обработка {(FIXED + EACH) / 0.5:.1f} с")
    print("   95-й процентиль, качество ответов, профиль нагрузки, отказ целого сервера")
    assert (working, servers) == (5, 2) and best < SERVICE[0] and worst < CEILING
