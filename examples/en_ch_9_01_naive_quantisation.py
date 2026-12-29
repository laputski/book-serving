"""The naive approach: one scale for the whole tensor, four bits per weight."""
import random


def quantise(weights: list[float], bits: int = 4) -> tuple[list[int], float]:
    top = 2 ** (bits - 1) - 1                         # 7 for four bits
    scale = max(abs(w) for w in weights) / top
    return [round(w / scale) for w in weights], scale


def report(name: str, weights: list[float], ordinary: int) -> int:
    levels, scale = quantise(weights)
    zeros = sum(q == 0 for q in levels[:ordinary])
    print(f"{name}: scale {scale:.4f}, zeros {zeros} of {ordinary}, "
          f"levels in use {len(set(levels[:ordinary]))}")
    return zeros


if __name__ == "__main__":
    rng = random.Random(9)
    tensor = [rng.gauss(0, 0.02) for _ in range(1_024)]
    report("no outlier", tensor, 1_024)
    lost = report("one outlier", tensor + [1.2], 1_024)
    assert lost == 1_024                              # every ordinary weight has become zero
