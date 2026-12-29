"""Бюджет мощности шкафа на 1,5 кВт с двумя картами."""
BUDGET = 1_500                   # Вт, требование Helix
HOST = 300                       # допущение: процессоры, память, накопители, вентиляторы
OTHER = 100                      # допущение: коммутатор и терминальный шлюз
EFFICIENCY = 0.90                # допущение: доля мощности, которую блок питания отдаёт узлу
RESERVE = 0.20                   # допущение: незанятая часть бюджета
CARDS = {"L4": 72, "RTX PRO 4500 SE": 165, "L40S": 350, "MI350P, 450 Вт": 450, "RTX PRO 6000 SE": 600}


def cabinet(card_watts: float, cards: int = 2) -> float:
    """Мощность на вводе шкафа, Вт."""
    return (cards * card_watts + HOST) / EFFICIENCY + OTHER


if __name__ == "__main__":
    usable = BUDGET * (1 - RESERVE)
    print(f"доступно {usable:.0f} Вт")
    for name, watts in CARDS.items():
        total = cabinet(watts)
        verdict = "проходит" if total <= usable else "без запаса" if total <= BUDGET else "не проходит"
        print(f"{name}: карты {2 * watts} Вт, шкаф {total:.0f} Вт, {total / BUDGET:.0%}, {verdict}")
    most = ((usable - OTHER) * EFFICIENCY - HOST) / 2
    print(f"наибольшая мощность карты {most:.0f} Вт")
    print(f"узел из восьми B200: {14_300 / 8_000:.1f}")
    assert cabinet(72) < usable < cabinet(350)
