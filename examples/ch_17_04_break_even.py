import math

INPUT, OUTPUT, TODAY = 1_500, 120, 159_840      # токены, документов в сутки
# Долларов за миллион токенов на входе и в ответе, доля цены для работы без срока.
PRICES = {
    "Qwen3 14B": (0.12, 0.24, 0.8),
    "Qwen3.5 9B": (0.17, 0.25, 1.0),
    "4–16 млрд параметров": (0.20, 0.20, 0.5),
}
HIGHEST, PEAK_SHARE = 1.62, 0.85                # документов/с у карты, допустимая загрузка на пике
NIGHT, EVEN = 6.6 / TODAY, 1 / 86400            # пиковая частота на один документ в сутки
KWH, STAFF_HOUR = 0.18 * 1.0677, 48.2 * 1.0677  # долларов
RENTED_HOUR, REPLICA_HOURS = 1.0064, 72.5
ON_DEMAND, ONE_YEAR, THREE_YEARS = 0.7068, 0.4453, 0.3181   # долларов за час при обязательстве


def managed(price: tuple[float, float, float], thinking: int = 0) -> float:
    return (INPUT * price[0] + (OUTPUT + thinking) * price[1]) / 1e4        # центов за документ


def cards(documents: float, peak: float) -> int:
    return math.ceil(documents * peak / HIGHEST / PEAK_SHARE) + 1           # и одна запасная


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
        print(f"{name}: {managed(price):.4f}, без срока {managed(price) * price[2]:.4f}, "
              f"с размышлением {managed(price, 1_000):.4f} цента")
    people = 100 * 12 * STAFF_HOUR * 40 / 365
    print("документов в сутки: карт и центов ночью, карт и центов при ровной нагрузке, аренда")
    for volume in (40_000, TODAY, 640_000, 2_560_000):
        rented = 100 * RENTED_HOUR * REPLICA_HOURS / TODAY + people / volume
        print(f"{volume:,}: {cards(volume, NIGHT)}, {own(volume, NIGHT):.3f}; "
              f"{cards(volume, EVEN)}, {own(volume, EVEN):.3f}; {rented:.3f}")
    for name, price in PRICES.items():
        points = [break_even(managed(price), peak) for peak in (NIGHT, EVEN)]
        print(f"порог, {name}: " + ", ".join(f"{p:,}" if p else "нет до 3,200,000" for p in points))
    print(f"предел при большом объёме: {own(1e9, NIGHT):.3f}, {own(1e9, EVEN):.3f}")
    print("сервис в год: " + ", ".join(f"${365 * TODAY * managed(p) / 100:,.0f}" for p in PRICES.values()))
    print(f"обязательство окупается с {ONE_YEAR / ON_DEMAND:.0%} и {THREE_YEARS / ON_DEMAND:.0%} часов")
    assert cards(TODAY, NIGHT) == 6 and abs(own(TODAY, NIGHT) - 0.0839) < 1e-4
