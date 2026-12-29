"""Fitting a card: memory, the prefill bound, the decode bound and the load profile."""
from dataclasses import dataclass
from math import ceil

LAYERS, OUTPUT = 6_945_767_424, 4_096 * 151_936       # Qwen3 8B, Chapter 1
READ = LAYERS + 2 * OUTPUT                            # bytes of weights per step
FILE = LAYERS + 2 * 1_244_967_936                     # bytes of weights in memory, Chapter 2
CACHE, ATTENTION = 147_456, 4 * 36 * 32 * 128         # bytes and operations per cached token


@dataclass(frozen=True)
class Card:
    name: str
    gib: int
    gb_per_s: float
    rate: float                                       # trillion operations/s
    watts: int


@dataclass(frozen=True)
class Profile:
    name: str
    prompt: int
    answer: int


@dataclass(frozen=True)
class Fit:
    sequences: int
    reader: float                                     # tokens/s for one reader at full load
    parts: dict[str, float]                           # s of card time per request

    @property
    def per_second(self) -> float:
        return 1 / sum(self.parts.values())


def fit(card: Card, p: Profile) -> Fit | None:
    free = (card.gib * 0.92 - 1.5) * 2**30 - FILE
    sequences = int(free // (ceil((p.prompt + p.answer) / 64) * 64 * CACHE))
    if sequences < 1:
        return None
    bandwidth, cached = card.gb_per_s * 1e9, p.prompt + p.answer // 2
    operations = 2 * LAYERS * p.prompt + 2 * OUTPUT + ATTENTION * p.prompt * (p.prompt + 1) / 2
    prefill = max(operations / (card.rate * 1e12), READ / bandwidth)
    step = (READ + sequences * cached * CACHE) / bandwidth
    return Fit(sequences, 1 / step, {
        "compute": prefill,
        "memory bandwidth": (p.answer - 1) * cached * CACHE / bandwidth,
        "memory size": (p.answer - 1) * READ / bandwidth / sequences,  # weights are read once for all
    })


HELIX = Profile("Helix", 3_200, 300)
OTHERS = (Profile("dialogue", 1_000, 600), Profile("document", 16_000, 200))
PLANT = (Card("L4", 24, 300, 242, 72), Card("RTX PRO 4000 SFF", 24, 432, 192.5, 70),
         Card("RTX PRO 4000", 24, 672, 322.5, 145), Card("A10", 24, 600, 125, 150), Card("Arc Pro B60", 24, 456, 197, 200))
POOL = (PLANT[0], Card("RTX PRO 4500 SE", 32, 800, 405.5, 165), Card("L40S", 48, 864, 733, 350),
        Card("RTX PRO 6000 SE", 96, 1_597, 1_000, 600), Card("H200 NVL", 141, 4_800, 1_670.5, 600),
        Card("MI350P", 144, 4_000, 2_300, 600))
ARRIVING = 48_000 / (8 * 3_600)                       # assumption: a day's requests arrive within 8 hours
SHARE = 0.5                                           # assumption: a server reaches half of the bound

if __name__ == "__main__":
    print(f"per plant {ARRIVING / 11:.2f} requests/s, in total {ARRIVING:.2f} requests/s")
    for card in PLANT:
        f = fit(card, HELIX)
        assert f is not None
        first = f.parts["compute"]
        alone = card.gb_per_s * 1e9 / (READ + 3_350 * CACHE)
        print(f"{card.name}: {first * 1000:.0f} ms, {int(2 / first)} in 2 s, {alone:.0f} and {f.reader:.0f} tokens/s, "
              f"{f.per_second:.2f} requests/s, {card.watts} W")
        assert int(2 / first) >= 5 and SHARE * f.per_second > ARRIVING / 11
    for profile in (HELIX, *OTHERS):
        print(profile.name)
        for card in POOL:
            f = fit(card, profile)
            if f is None:
                print(f"  {card.name}: does not fit")
                continue
            cards = ceil(ARRIVING / (SHARE * f.per_second)) + 1       # one card in case of failure
            shares = ", ".join(f"{name} {part * f.per_second:.0%}" for name, part in f.parts.items())
            print(f"  {card.name}: {f.sequences} requests at once, {f.reader:.0f} tokens/s, {f.per_second:.2f} requests/s, "
                  f"{cards} cards, {cards * card.watts} W; {shares}")
