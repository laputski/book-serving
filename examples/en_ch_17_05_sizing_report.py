import math
from itertools import combinations

# name: value, lower and upper bound, basis
INPUTS: dict[str, tuple[float, float, float, str]] = {
    "documents a day": (159_840, 79_920, 319_680, "assumption"),
    "peak rate, documents/s": (6.6, 3.7, 6.6, "assumption"),
    "speed against the calculated one": (1.0, 0.5, 1.0, "calculation, chapter 6"),
    "price of a card, $": (4_367, 4_367, 5_560, "price list"),
    "price of a server, $": (14_404, 14_404, 21_208, "price list"),
    "years of depreciation": (4, 3, 6, "assumption"),
    "maintenance, share a year": (0.05, 0.0, 0.1, "assumption"),
    "rack unit, $ a month": (100, 50, 200, "assumption"),
    "electricity, euros per kWh": (0.18, 0.0928, 0.2666, "Eurostat"),
    "PUE": (1.52, 1.36, 1.52, "survey"),
    "staff hours a month": (40, 20, 80, "assumption"),
    "staff hour, euros": (48.2, 30.6, 58.5, "Eurostat"),
}
LIMIT, CEILING, SERVICE, EURO = 8.0, 2.0, (0.0209, 0.0324), 1.0677     # seconds, cents, cents, dollars per euro
FIXED, EACH = 120 * 0.0273, 1.5 * 0.0613 + 120 * 0.00165   # seconds per document and per occupied place


def replica(speed: float) -> tuple[int, float]:
    """Places that fit the time limit, and documents/s of a card."""
    places = min(10, int((LIMIT * speed - FIXED) / EACH))
    return places, speed * places / (FIXED + EACH * places)


def fleet(x: list[float]) -> tuple[int, int]:
    """Working cards, and servers for them and one spare card."""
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
    print("1. Assumptions")
    for name, (value, low, high, basis) in INPUTS.items():
        print(f"   {name}: {value:,g} ({low:,g} ... {high:,g}), {basis}")
    print(f"2. Cards: {working} for the peak and 1 spare, servers {servers}")
    print(f"3. Document: {base:.3f} cents, ceiling {CEILING:g}, margin of {CEILING / base:.0f} times; "
          f"service {SERVICE[0]:.3f} ... {SERVICE[1]:.3f}")
    print("4. Sensitivity")
    rows = []
    for i, (name, bounds) in enumerate(INPUTS.items()):
        ends = [cents([*INPUTS_BASE[:i], end, *INPUTS_BASE[i + 1:]]) for end in bounds[1:3]]
        rows.append((max(*ends, base) - min(*ends, base), name, ends))
    for spread, name, ends in sorted(rows, reverse=True):
        print(f"   {name}: {ends[0]:.3f} ... {ends[1]:.3f}, spread {spread:.3f}")
    choices = [[end for _, end in sorted((cents([*INPUTS_BASE[:i], e, *INPUTS_BASE[i + 1:]]), e) for e in bounds[:3])]
               for i, bounds in enumerate(INPUTS.values())]
    best, worst = cents([c[0] for c in choices]), cents([c[-1] for c in choices])
    print(f"   everything in favour of own cards {best:.3f}, everything against {worst:.3f} cents")
    for rate in SERVICE:
        needed = next(k for k in range(13) if any(
            cents([c[0] if i in some else INPUTS_BASE[i] for i, c in enumerate(choices)]) < rate for some in combinations(range(12), k)))
        print(f"   below {rate:.3f}: favourable inputs needed {needed} of 12")
    print("5. Not verified")
    print(f"   speed: below {(FIXED + 10 * EACH) / LIMIT:.0%} of the calculated one ten places do not fit in {LIMIT:g} s")
    for speed in (0.8, 0.5):
        x = [*INPUTS_BASE[:2], speed, *INPUTS_BASE[3:]]
        print(f"   {speed:.0%}: places {replica(speed)[0]}, cards {fleet(x)[0] + 1}, cents {cents(x):.3f}, "
              f"processing {(FIXED + EACH * replica(speed)[0]) / speed:.1f} s")
    print(f"   50%, one document: processing {(FIXED + EACH) / 0.5:.1f} s")
    print("   95th percentile, quality of the answers, load profile, loss of a whole server")
    assert (working, servers) == (5, 2) and best < SERVICE[0] and worst < CEILING
