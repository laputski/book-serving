"""Перекос нагрузки на экспертов: шаг заканчивается вместе с самой загруженной картой."""
import random
from statistics import mean

EXPERTS, CHOSEN, LAYERS = 256, 8, 58
TOKENS = 4_096                              # токенов в одном шаге
SKEW = 0.5                                  # допущение: доля эксперта падает как 1 / место^0,5
EXPERT_GIB = 3 * 7168 * 2048 / 1024**3


def step_load(rng: random.Random, popularity: list[float]) -> list[int]:
    """Сколько раз токены шага выбрали каждого эксперта."""
    load = [0] * EXPERTS
    for expert in rng.choices(range(EXPERTS), popularity, k=TOKENS * CHOSEN):
        load[expert] += 1
    return load


def in_order(_: list[int], cards: int, copies: int) -> list[list[int]]:
    """Размещение по номерам: при восьми картах на первой эксперты 0-31, на второй 32-63."""
    size = EXPERTS // cards
    return [list(range(c * size, (c + 1) * size)) for c in range(cards)]


def balanced(seen: list[int], cards: int, copies: int) -> list[list[int]]:
    """Копии получают самые загруженные эксперты, затем каждая копия идёт на самую свободную карту."""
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
    """Средняя нагрузка карты, делённая на наибольшую. Копии делят нагрузку поровну."""
    count = [sum(card.count(e) for card in held) for e in range(EXPERTS)]
    work = [sum(load[e] / count[e] for e in card) for card in held]
    return mean(work) / max(work)


if __name__ == "__main__":
    print("карт; размещение; копий; сбалансированность; ожидание, %; память на карту, ГиБ")
    results = {}
    for cards, name, place, copies in ((8, "по номерам", in_order, 0), (8, "по нагрузке", balanced, 0),
                                       (8, "по нагрузке", balanced, 32), (64, "по номерам", in_order, 0),
                                       (64, "по нагрузке", balanced, 0), (64, "по нагрузке", balanced, 64)):
        rng, ratios = random.Random(10), []
        for _ in range(LAYERS):
            popularity = [1 / place_number ** SKEW for place_number in range(1, EXPERTS + 1)]
            rng.shuffle(popularity)
            seen, now = step_load(rng, popularity), step_load(rng, popularity)
            # Размещение выбрано по прошлой нагрузке, а работает на новой.
            ratios.append(balancedness(place(seen, cards, copies), now))
        # Слои идут по очереди, поэтому ожидания всех слоёв складываются.
        slowdown = results[cards, place, copies] = mean(1 / r for r in ratios)
        print(f"{cards}; {name}; {copies}; {1 / slowdown:.2f}; {(slowdown - 1) * 100:.0f}; {copies / cards * LAYERS * EXPERT_GIB:.1f}")
    top = 1 / sum(1 / n ** SKEW for n in range(1, EXPERTS + 1))
    print(f"на самого загруженного эксперта приходится {top:.1%} выборов, на карту из 64 в среднем {1 / 64:.1%}")
    assert results[8, balanced, 0] < results[8, in_order, 0] < results[64, in_order, 0]
    assert results[64, balanced, 64] < results[64, balanced, 0]
