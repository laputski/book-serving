import math

INPUT, OUTPUT, TODAY = 1_500, 120, 159_840      # tokens, documents a day
# Dollars per million tokens in and out, share of the price for work without a deadline.
PRICES = {
    "Qwen3 14B": (0.12, 0.24, 0.8),
    "Qwen3.5 9B": (0.17, 0.25, 1.0),
    "4B to 16B parameters": (0.20, 0.20, 0.5),
}
HIGHEST, PEAK_SHARE = 1.62, 0.85                # documents/s of a card, utilisation allowed at the peak
NIGHT, EVEN = 6.6 / TODAY, 1 / 86400            # peak rate per daily document
KWH, STAFF_HOUR = 0.18 * 1.0677, 48.2 * 1.0677  # dollars
RENTED_HOUR, REPLICA_HOURS = 1.0064, 72.5
ON_DEMAND, ONE_YEAR, THREE_YEARS = 0.7068, 0.4453, 0.3181   # dollars per hour with a commitment


def managed(price: tuple[float, float, float], thinking: int = 0) -> float:
    return (INPUT * price[0] + (OUTPUT + thinking) * price[1]) / 1e4        # cents per document


def cards(documents: float, peak: float) -> int:
    return math.ceil(documents * peak / HIGHEST / PEAK_SHARE) + 1           # and one spare


def own(documents: float, peak: float) -> float:
    n = cards(documents, peak)
    servers = math.ceil(n / 4)
    purchase = n * 4_367 + servers * 14_404
    energy = (servers * 300 + n * 72) / 0.9 * 1.52 * 8.76 * KWH
    year = purchase * (1 / 4 + 0.05) + energy + servers * 2_400 + 12 * STAFF_HOUR * (36 + 2 * servers)
    return 100 * year / 365 / documents


def break_even(price: float, peak: float, most: int = 3_200_000) -> int | None:
    dear = [v for v in range(1_000, most + 1, 1_000) if own(v, peak) >= price]
    return None if dear[-1] == most else dear[-1] + 1_000


if __name__ == "__main__":
    for name, price in PRICES.items():
        print(f"{name}: {managed(price):.4f}, without a deadline {managed(price) * price[2]:.4f}, "
              f"with thinking {managed(price, 1_000):.4f} cents")
    people = 100 * 12 * STAFF_HOUR * 40 / 365
    print("documents a day: cards and cents at night, cards and cents with an even load, rented")
    for volume in (40_000, TODAY, 640_000, 2_560_000):
        rented = 100 * RENTED_HOUR * REPLICA_HOURS / TODAY + people / volume
        print(f"{volume:,}: {cards(volume, NIGHT)}, {own(volume, NIGHT):.3f}; "
              f"{cards(volume, EVEN)}, {own(volume, EVEN):.3f}; {rented:.3f}")
    for name, price in PRICES.items():
        points = [break_even(managed(price), peak) for peak in (NIGHT, EVEN)]
        print(f"break-even, {name}: " + ", ".join(f"{p:,}" if p else "none up to 3,200,000" for p in points))
    print(f"limit at a large volume: {own(1e9, NIGHT):.3f}, {own(1e9, EVEN):.3f}")
    print("service a year: " + ", ".join(f"${365 * TODAY * managed(p) / 100:,.0f}" for p in PRICES.values()))
    print(f"a commitment pays off from {ONE_YEAR / ON_DEMAND:.0%} and {THREE_YEARS / ON_DEMAND:.0%} of the hours")
    assert cards(TODAY, NIGHT) == 6 and abs(own(TODAY, NIGHT) - 0.0839) < 1e-4
