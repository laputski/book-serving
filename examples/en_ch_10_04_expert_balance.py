"""Expert load imbalance: a step ends together with the busiest card."""
import random
from statistics import mean

EXPERTS, CHOSEN, LAYERS = 256, 8, 58
TOKENS = 4_096                              # tokens in one step
SKEW = 0.5                                  # assumption: the share of an expert falls as 1 / place^0.5
EXPERT_GIB = 3 * 7168 * 2048 / 1024**3


def step_load(rng: random.Random, popularity: list[float]) -> list[int]:
    """How often the tokens of a step chose each expert."""
    load = [0] * EXPERTS
    for expert in rng.choices(range(EXPERTS), popularity, k=TOKENS * CHOSEN):
        load[expert] += 1
    return load


def in_order(_: list[int], cards: int, copies: int) -> list[list[int]]:
    """Placement by number: with eight cards the first holds experts 0-31, the second 32-63."""
    size = EXPERTS // cards
    return [list(range(c * size, (c + 1) * size)) for c in range(cards)]


def balanced(seen: list[int], cards: int, copies: int) -> list[list[int]]:
    """The busiest experts get copies, then every copy goes to the least loaded card."""
    count = [1] * EXPERTS
    for _ in range(copies):
        count[max(range(EXPERTS), key=lambda e: seen[e] / count[e])] += 1
    slots = (EXPERTS + copies) // cards
    held: list[list[int]] = [[] for _ in range(cards)]
    filled = [0.0] * cards
    replicas = [e for e in range(EXPERTS) for _ in range(count[e])]
    for e in sorted(replicas, key=lambda e: -seen[e] / count[e]):
        card = min((c for c in range(cards) if len(held[c]) < slots), key=lambda c: filled[c])
        held[card].append(e)
        filled[card] += seen[e] / count[e]
    return held


def balancedness(held: list[list[int]], load: list[int]) -> float:
    """Mean load of a card over the maximum. Copies share the load equally."""
    count = [sum(card.count(e) for card in held) for e in range(EXPERTS)]
    work = [sum(load[e] / count[e] for e in card) for card in held]
    return mean(work) / max(work)


if __name__ == "__main__":
    print("cards; placement; copies; balancedness; waiting, %; memory per card, GiB")
    results = {}
    for cards, name, place, copies in ((8, "by number", in_order, 0), (8, "by load", balanced, 0),
                                       (8, "by load", balanced, 32), (64, "by number", in_order, 0),
                                       (64, "by load", balanced, 0), (64, "by load", balanced, 64)):
        rng, ratios = random.Random(10), []
        for _ in range(LAYERS):
            popularity = [1 / place_number ** SKEW for place_number in range(1, EXPERTS + 1)]
            rng.shuffle(popularity)
            seen, now = step_load(rng, popularity), step_load(rng, popularity)
            # The placement follows the past load and works on a new one.
            ratios.append(balancedness(place(seen, cards, copies), now))
        # Layers run in turn, so the waits of all layers add up.
        slowdown = results[cards, place, copies] = mean(1 / r for r in ratios)
        print(f"{cards}; {name}; {copies}; {1 / slowdown:.2f}; {(slowdown - 1) * 100:.0f}; {copies / cards * LAYERS * EXPERT_GIB:.1f}")
    top = 1 / sum(1 / n ** SKEW for n in range(1, EXPERTS + 1))
    print(f"the busiest expert takes {top:.1%} of the choices, a card of 64 takes on average {1 / 64:.1%}")
    assert results[8, balanced, 0] < results[8, in_order, 0] < results[64, in_order, 0]
    assert results[64, balanced, 64] < results[64, balanced, 0]
