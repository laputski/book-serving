"""Chargeback: usage records become shares whose sum is the cost of the fleet."""
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN, PLACES = 27.3, 1.65, 0.0613, 24    # the step model of Chapter 6
UNCACHED, OUTPUT = PER_TOKEN, STEP / PLACES + PER_SEQUENCE    # ms of card time per token, Section 15.3
CACHED = UNCACHED / 10                # a convention: a repeat takes almost no card time but holds cache memory
FLEET, CARDS, DAY = 100.0, 8, 86_400  # conventional units per day, cards, seconds


@dataclass(frozen=True)
class Unit:
    requests: int                     # assumption: requests per day
    prompt: int                       # prompt tokens, Chapter 7
    shared: int                       # of these the shared beginning
    answer: int                       # mean answer length
    reserve: float                    # assumption: the share of the fleet the unit ordered in advance


UNITS = {"consumer": Unit(160_000, 600, 450, 80, 0.20),
         "enterprise": Unit(50_000, 1_500, 1_100, 250, 0.20),
         "home internet": Unit(80_000, 900, 650, 120, 0.15),
         "wholesale": Unit(25_000, 2_500, 1_700, 400, 0.15),
         "network operations": Unit(35_000, 6_000, 1_800, 300, 0.30)}


def journal() -> Iterator[tuple[str, dict[str, int]]]:
    """The gateway writes a line per answer: who asked and what the server returned in usage."""
    rng = random.Random(15)
    for name, u in UNITS.items():
        for _ in range(u.requests):
            hit = rng.random() < 0.97                         # assumption: in 3% of cases the beginning was evicted
            yield name, {"prompt_tokens": u.prompt, "cached_tokens": u.shared if hit else 0,
                         "completion_tokens": rng.randint(u.answer // 2, u.answer * 3 // 2)}


def rounded(parts: dict[str, float], total: float) -> dict[str, float]:
    """Rounding to hundredths that keeps the sum (the largest remainder method)."""
    cents = {k: int(v * 100) for k, v in parts.items()}
    rest = round(total * 100) - sum(cents.values())
    for k in sorted(parts, key=lambda k: parts[k] * 100 - cents[k], reverse=True)[:rest]:
        cents[k] += 1
    return {k: c / 100 for k, c in cents.items()}


if __name__ == "__main__":
    tokens = Counter[str]()
    time, kinds = defaultdict[str, float](float), defaultdict[str, float](float)
    for name, usage in journal():
        cached, output = usage["cached_tokens"], usage["completion_tokens"]
        fresh = usage["prompt_tokens"] - cached
        tokens[name] += usage["prompt_tokens"] + output
        for kind, cost in (("cached", cached * CACHED), ("uncached", fresh * UNCACHED), ("answer", output * OUTPUT)):
            time[name] += cost / 1_000                        # seconds of card time
            kinds[kind] += cost / 1_000
    capacity = CARDS * DAY
    used = sum(time.values())
    price = FLEET / capacity                                  # conventional units per second of a card
    print(f"fleet: {capacity:,} s of card time per day, usage at a full batch {used:,.0f} s, {used / capacity:.1%}")
    print("usage: " + ", ".join(f"{k} {v / used:.1%}" for k, v in kinds.items()))
    idle = FLEET - used * price
    print(f"usage costs {used * price:.2f} units, idle time {idle:.2f}")
    by_tokens = rounded({n: FLEET * t / sum(tokens.values()) for n, t in tokens.items()}, FLEET)
    by_use = rounded({n: FLEET * t / used for n, t in time.items()}, FLEET)
    by_reserve = rounded({n: t * price + idle * UNITS[n].reserve for n, t in time.items()}, FLEET)
    for n in UNITS:
        print(f"{n}: {tokens[n] / 1e6:.1f} million tokens, card {time[n]:,.0f} s; flat per token {by_tokens[n]:.2f}, "
              f"idle by usage {by_use[n]:.2f}, idle by reservation {by_reserve[n]:.2f} "
              f"(usage {time[n] * price:.2f} + idle {idle * UNITS[n].reserve:.2f})")
    for title, bill in (("flat per token", by_tokens), ("by usage", by_use), ("by reservation", by_reserve)):
        assert round(sum(bill.values()), 2) == FLEET
        print(f"{title}: sum {sum(bill.values()):.2f}")
    assert abs(sum(u.reserve for u in UNITS.values()) - 1) < 1e-9
