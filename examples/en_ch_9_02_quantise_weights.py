"""Scale, zero point and granularity: the error of quantisation on synthetic weights."""
import random
from collections.abc import Iterable
from math import sqrt

Matrix = list[list[float]]


def round_trip(values: list[float], bits: int, symmetric: bool = True) -> list[float]:
    """Quantise with one scale and restore: what the model computes with afterwards."""
    if symmetric:
        low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        scale, zero = max(abs(v) for v in values) / high, 0
    else:
        low, high = 0, 2**bits - 1
        bottom, top = min(0.0, *values), max(0.0, *values)
        scale = (top - bottom) / high
        zero = round(-bottom / scale)                 # the integer that stands for 0.0
    return [(min(high, max(low, round(v / scale) + zero)) - zero) * scale for v in values]


def by_group(row: list[float], size: int, bits: int, symmetric: bool = True) -> list[float]:
    pieces = (round_trip(row[i:i + size], bits, symmetric) for i in range(0, len(row), size))
    return [v for piece in pieces for v in piece]


def error(before: Iterable[float], after: Iterable[float]) -> float:
    """Root-mean-square error as a share of the root-mean-square value."""
    pairs = list(zip(before, after, strict=True))
    return sqrt(sum((a - b) ** 2 for a, b in pairs) / sum(a * a for a, _ in pairs))


def flat(matrix: Matrix) -> list[float]:
    return [v for row in matrix for v in row]


def synthetic(rng: random.Random) -> Matrix:
    """64 output channels of 1,024 weights, unequal spread, one outlier per 1,000 weights."""
    spread = [0.01 * 4 ** rng.random() for _ in range(64)]
    return [[rng.gauss(0, s) * (8 if rng.random() < 0.001 else 1) for _ in range(1_024)] for s in spread]


if __name__ == "__main__":
    rng = random.Random(9)
    w = synthetic(rng)
    results = {}
    for bits in (8, 4):
        size = len(w) * len(w[0])
        results["tensor", bits] = error(flat(w), round_trip(flat(w), bits)), bits + 16 / size
        results["channel", bits] = error(flat(w), flat([round_trip(r, bits) for r in w])), bits + 16 / 1_024
        for group in (128, 32):
            restored = flat([by_group(r, group, bits) for r in w])
            results[f"group {group}", bits] = error(flat(w), restored), bits + 16 / group
    for (name, bits), (e, cost) in results.items():
        print(f"{bits} bits, {name}: error {e:.1%}, {cost:.3f} bits per weight")

    skewed = [abs(rng.gauss(0, 1)) for _ in range(4_096)]   # one-sided values
    for symmetric in (True, False):
        loss = error(skewed, round_trip(skewed, 4, symmetric))
        print(f"one-sided, symmetric scale {symmetric}: error {loss:.1%}")

    others = [rng.gauss(0, 0.02) for _ in range(127)]
    for largest in (0.05, 0.1, 0.2, 0.4):             # the largest value of the group
        restored = round_trip([*others, largest], 4)[:127]
        print(f"largest {largest}: step {largest / 7:.4f}, "
              f"error of the other 127 {error(others, restored):.0%}")

    errors = [results[name, 4][0] for name in ("tensor", "channel", "group 128", "group 32")]
    assert errors == sorted(errors, reverse=True)     # a smaller group gives a smaller error
