"""Speed bounds for prefill and decode from two characteristics of a card."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Card:
    operations: float                 # peak compute rate, operations per second
    bandwidth: float                  # peak memory bandwidth, bytes per second


@dataclass(frozen=True)
class Work:
    """What the accelerator does in one step."""
    operations: float
    bytes: float

    def times(self, card: Card) -> tuple[float, float]:
        """Milliseconds the operations take and milliseconds the memory traffic takes."""
        return 1000 * self.operations / card.operations, 1000 * self.bytes / card.bandwidth


# Qwen3 8B: the parameters of the 36 layers are in FP8, the output matrix is in BF16.
LAYERS = 6_945_767_424                # parameters, one byte each
OUTPUT = 4_096 * 151_936              # parameters, two bytes each
WEIGHTS = LAYERS + 2 * OUTPUT         # bytes read in every step
CACHE = 147_456                       # bytes of KV cache per token
ATTENTION = 4 * 36 * 32 * 128         # operations per cached token: 36 layers, 32 heads of size 128


def prefill(prompt: int) -> Work:
    attention = ATTENTION * prompt * (prompt + 1) / 2
    return Work(2 * LAYERS * prompt + 2 * OUTPUT + attention, WEIGHTS + CACHE * prompt)


def decode(sequences: int, cached: int, weights: int = WEIGHTS) -> Work:
    one = 2 * (LAYERS + OUTPUT) + ATTENTION * cached
    return Work(one * sequences, weights + CACHE * cached * sequences)


L4 = Card(operations=242e12, bandwidth=300e9)     # NVIDIA L4, FP8 without sparsity
M3_MAX_BANDWIDTH = 400e9                          # Apple M3 Max with 40 GPU cores
LAPTOP_WEIGHTS = {"Q4_K_M": 4_671_766_528, "Q8_0": 8_042_336_256}   # the file less the embedding table

if __name__ == "__main__":
    print(f"weights read per step: {WEIGHTS / 2**30:.2f} GiB, {WEIGHTS / 1e9:.2f} GB")
    compute, memory = prefill(3_200).times(L4)
    print(f"prefill of 3,200 tokens: {prefill(3_200).operations / 1e12:.1f} trillion operations, "
          f"compute {compute:.0f} ms, memory {memory:.0f} ms, bound {3_200 / compute * 1000:.0f} tokens/s")
    print(f"in 2 s: {2000 // compute:.0f} prefills, the next one ends at {(2000 // compute + 1) * compute / 1000:.1f} s")
    for sequences in (1, 8, 24):
        work = decode(sequences, cached=3_350)
        compute, memory = work.times(L4)
        print(f"decode, sequences: {sequences}, {work.bytes / 1e9:.2f} GB, compute {compute:.2f} ms, memory {memory:.1f} ms, "
              f"{1000 / memory:.1f} tokens/s each, {1000 * sequences / memory:.0f} tokens/s in total")
        assert memory > 15 * compute
    print(f"an answer of 300 tokens beside 23 others: {299 * memory / 1000:.0f} s")
    most = decode(1, 3_350).operations / (CACHE * 3_350)      # the caches alone, with no weights to read
    print(f"limit for many sequences: {L4.bandwidth / (CACHE * 3_350):.0f} tokens/s, {most:.0f} operations per byte")
    _, memory = decode(1, 3_350, weights=2 * (LAYERS + OUTPUT)).times(L4)
    print(f"BF16 weights, 1 sequence: {memory:.1f} ms, {1000 / memory:.1f} tokens/s")
    for name, weights in LAPTOP_WEIGHTS.items():
        row = [M3_MAX_BANDWIDTH / (weights + CACHE * cached) for cached in (1_024, 8_192, 32_000)]
        print(f"M3 Max, {name}: " + ", ".join(f"{speed:.1f}" for speed in row) + " tokens/s")
    print(f"card: {L4.operations / L4.bandwidth:.0f} operations per byte")
    steps = {"prefill": prefill(3_200)} | {f"decode, sequences: {n}": decode(n, 3_350) for n in (1, 24)}
    for label, work in steps.items():
        intensity = work.operations / work.bytes
        rate = min(L4.operations, L4.bandwidth * intensity)
        print(f"{label}: {intensity:.1f} operations per byte, attainable {rate / 1e12:.2f} trillion/s, "
              f"{rate / L4.operations:.1%} of the peak")
    even = next(n for n in range(1, 3_200) if prefill(n).times(L4)[0] >= prefill(n).times(L4)[1])
    print(f"prefill is limited by compute from {even} tokens")
    layer = LAYERS / 36
    print(f"one layer: {layer / 1e6:.0f} MB, {2 * layer / 1e6:.0f} million operations per token, "
          f"read in {1e3 * layer / L4.bandwidth:.2f} ms, computed in {1e6 * 2 * layer / L4.operations:.1f} µs")
