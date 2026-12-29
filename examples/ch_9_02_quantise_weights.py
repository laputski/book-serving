"""Масштаб, нулевая точка и гранулярность: ошибка квантизации на искусственных весах."""
import random
from collections.abc import Iterable
from math import sqrt

Matrix = list[list[float]]


def round_trip(values: list[float], bits: int, symmetric: bool = True) -> list[float]:
    """Квантизация с одним масштабом и восстановление: этими числами модель и считает."""
    if symmetric:
        low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        scale, zero = max(abs(v) for v in values) / high, 0
    else:
        low, high = 0, 2**bits - 1
        bottom, top = min(0.0, *values), max(0.0, *values)
        scale = (top - bottom) / high
        zero = round(-bottom / scale)                 # целое число, которое обозначает 0,0
    return [(min(high, max(low, round(v / scale) + zero)) - zero) * scale for v in values]


def by_group(row: list[float], size: int, bits: int, symmetric: bool = True) -> list[float]:
    pieces = (round_trip(row[i:i + size], bits, symmetric) for i in range(0, len(row), size))
    return [v for piece in pieces for v in piece]


def error(before: Iterable[float], after: Iterable[float]) -> float:
    """Среднеквадратичная ошибка в долях среднеквадратичного значения."""
    pairs = list(zip(before, after, strict=True))
    return sqrt(sum((a - b) ** 2 for a, b in pairs) / sum(a * a for a, _ in pairs))


def flat(matrix: Matrix) -> list[float]:
    return [v for row in matrix for v in row]


def synthetic(rng: random.Random) -> Matrix:
    """64 выходных канала по 1 024 веса, разброс у каналов разный, один выброс на 1 000 весов."""
    spread = [0.01 * 4 ** rng.random() for _ in range(64)]
    return [[rng.gauss(0, s) * (8 if rng.random() < 0.001 else 1) for _ in range(1_024)] for s in spread]


if __name__ == "__main__":
    rng = random.Random(9)
    w = synthetic(rng)
    results = {}
    for bits in (8, 4):
        size = len(w) * len(w[0])
        results["тензор", bits] = error(flat(w), round_trip(flat(w), bits)), bits + 16 / size
        results["канал", bits] = error(flat(w), flat([round_trip(r, bits) for r in w])), bits + 16 / 1_024
        for group in (128, 32):
            restored = flat([by_group(r, group, bits) for r in w])
            results[f"группа {group}", bits] = error(flat(w), restored), bits + 16 / group
    for (name, bits), (e, cost) in results.items():
        print(f"{bits} бит, {name}: ошибка {e:.1%}, {cost:.3f} бит на вес")

    skewed = [abs(rng.gauss(0, 1)) for _ in range(4_096)]   # значения одного знака
    for symmetric in (True, False):
        loss = error(skewed, round_trip(skewed, 4, symmetric))
        print(f"один знак, симметричный масштаб {symmetric}: ошибка {loss:.1%}")

    others = [rng.gauss(0, 0.02) for _ in range(127)]
    for largest in (0.05, 0.1, 0.2, 0.4):             # наибольшее значение группы
        restored = round_trip([*others, largest], 4)[:127]
        print(f"наибольшее {largest}: шаг {largest / 7:.4f}, "
              f"ошибка остальных 127 {error(others, restored):.0%}")

    errors = [results[name, 4][0] for name in ("тензор", "канал", "группа 128", "группа 32")]
    assert errors == sorted(errors, reverse=True)     # чем меньше группа, тем меньше ошибка
