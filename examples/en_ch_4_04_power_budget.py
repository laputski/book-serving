"""The power budget of a 1.5 kW cabinet with two cards."""
BUDGET = 1_500                   # W, required by Helix
HOST = 300                       # assumption: processors, memory, drives, fans
OTHER = 100                      # assumption: a switch and a terminal gateway
EFFICIENCY = 0.90                # assumption: share of input power the supply delivers
RESERVE = 0.20                   # assumption: part of the budget left free
CARDS = {"L4": 72, "RTX PRO 4500 SE": 165, "L40S": 350, "MI350P, 450 W": 450, "RTX PRO 6000 SE": 600}


def cabinet(card_watts: float, cards: int = 2) -> float:
    """Power at the inlet of the cabinet, W."""
    return (cards * card_watts + HOST) / EFFICIENCY + OTHER


if __name__ == "__main__":
    usable = BUDGET * (1 - RESERVE)
    print(f"usable {usable:.0f} W")
    for name, watts in CARDS.items():
        total = cabinet(watts)
        verdict = "passes" if total <= usable else "no reserve" if total <= BUDGET else "fails"
        print(f"{name}: cards {2 * watts} W, cabinet {total:.0f} W, {total / BUDGET:.0%}, {verdict}")
    most = ((usable - OTHER) * EFFICIENCY - HOST) / 2
    print(f"largest card power {most:.0f} W")
    print(f"a node of eight B200: {14_300 / 8_000:.1f}")
    assert cabinet(72) < usable < cabinet(350)
