"""Наивный подход: один масштаб на весь тензор, четыре бита на вес."""
import random


def quantise(weights: list[float], bits: int = 4) -> tuple[list[int], float]:
    top = 2 ** (bits - 1) - 1                         # 7 для четырёх бит
    scale = max(abs(w) for w in weights) / top
    return [round(w / scale) for w in weights], scale


def report(name: str, weights: list[float], ordinary: int) -> int:
    levels, scale = quantise(weights)
    zeros = sum(q == 0 for q in levels[:ordinary])
    print(f"{name}: масштаб {scale:.4f}, нулей {zeros} из {ordinary}, "
          f"занято уровней {len(set(levels[:ordinary]))}")
    return zeros


if __name__ == "__main__":
    rng = random.Random(9)
    tensor = [rng.gauss(0, 0.02) for _ in range(1_024)]
    report("без выброса", tensor, 1_024)
    lost = report("один выброс", tensor + [1.2], 1_024)
    assert lost == 1_024                              # все обычные веса стали нулями
