"""Load a prefix or recompute it: a comparison by the speed of the link."""
from dataclasses import dataclass

BYTES_PER_TOKEN = 147_456             # KV cache of Qwen3 8B, 16 bits, chapter 2
L4_PREFILL = 0.0613                   # ms per token, chapter 6
START_DELAY = 10.0                    # assumption: lookup, opening a file, queueing, ms


@dataclass(frozen=True)
class Card:
    name: str
    prefill: float                    # ms per token
    host: float                       # GB/s from host memory to the card, one direction


@dataclass(frozen=True)
class Tier:
    name: str
    bandwidth: float                  # GB/s = 10^9 bytes a second


# Prefill is bound by compute, so its time is inverse to the FP8 rate (242 and 1,670.5 trillion ops a second).
CARDS = (Card("L4", L4_PREFILL, 64 / 2), Card("H200 NVL", L4_PREFILL * 242 / 1_670.5, 128 / 2))
OTHERS = (Tier("network 100 Gbit/s", 100 / 8), Tier("drive", 6.8), Tier("network 10 Gbit/s", 10 / 8))


def load_ms(tokens: int, tier: Tier) -> float:
    return tokens * BYTES_PER_TOKEN / (tier.bandwidth * 1e9) * 1e3


def break_even(card: Card) -> float:
    """The link speed in GB/s at which loading and computing take the same time."""
    return BYTES_PER_TOKEN / (card.prefill * 1e-3) / 1e9


def shortest(card: Card, tier: Tier) -> float:
    """The prefix from which loading pays off when it has a fixed delay."""
    gain = card.prefill - load_ms(1, tier)
    return START_DELAY / gain if gain > 0 else float("inf")


if __name__ == "__main__":
    prefix = 4_096
    print(f"prefix {prefix:,} tokens, {prefix * BYTES_PER_TOKEN / 1e6:.0f} MB")
    for card in CARDS:
        tiers = (Tier("host memory", card.host), *OTHERS)
        speed = break_even(card)
        print(f"{card.name}: compute {prefix * card.prefill:.1f} ms, "
              f"break-even {speed:.1f} GB/s or {speed * 8:.0f} Gbit/s")
        for tier in tiers:
            loaded = load_ms(prefix, tier)
            pays = shortest(card, tier)
            print(f"  {tier.name}, {tier.bandwidth:.4g} GB/s: load {loaded:.1f} ms, "
                  + ("never pays off" if pays == float("inf") else f"pays off from {pays:,.0f} tokens"))
            assert (loaded < prefix * card.prefill) == (tier.bandwidth > speed)

    # 64 dialogues of block_hash_cache: blocks of the working set, prefill tokens per prompt.
    needed, recomputed, unavoidable = 6_225, 3_264, 433
    host = Tier("host memory", CARDS[0].host)
    moved = load_ms(recomputed - unavoidable, host)
    print(f"the working set of 64 dialogues is {needed * 64 * BYTES_PER_TOKEN / 1e9:.1f} GB, "
          f"1 GB holds {1e9 / BYTES_PER_TOKEN:,.0f} tokens")
    print(f"a prompt without offloading {recomputed * L4_PREFILL:.0f} ms, with host memory "
          f"{unavoidable * L4_PREFILL:.0f} + {moved:.0f} = {unavoidable * L4_PREFILL + moved:.0f} ms")
