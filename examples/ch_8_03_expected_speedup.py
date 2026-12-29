"""Ожидаемый выигрыш спекулятивного декодирования по модели шага из раздела 1.4."""
from __future__ import annotations

from dataclasses import dataclass

OPERATIONS, BANDWIDTH = 733e12, 864e9     # NVIDIA L40S: операции FP8 в секунду, байты в секунду
CACHED, GIB = 1_240, 2**30                # токенов в кэше одного запроса
CACHE_MEMORY = (48 * 0.92 - 1.5) * GIB - 9_435_703_296    # раздел 5.6: остаётся под кэш


@dataclass(frozen=True)
class Model:
    step_bytes: int                       # веса, которые читает каждый шаг
    file_bytes: int                       # веса, которые лежат в памяти карты
    cache_bytes: int                      # кэш на токен
    operations: int                       # на токен без внимания
    attention: int                        # на каждый токен в кэше


TARGET = Model(8_190_427_136, 9_435_703_296, 147_456, 2 * (6_945_767_424 + 4_096 * 151_936), 4 * 36 * 32 * 128)
SMALL = Model(440_401_920 + 2 * 1_024 * 151_936, 1_062_975_744, 114_688, 2 * (440_401_920 + 1_024 * 151_936), 4 * 28 * 16 * 128)
EAGLE3 = Model(799_047_680, 799_047_680, 4_096, 799_047_680, 4 * 1 * 32 * 128)
DRAFTS: dict[str, Model | None] = {"Qwen3 0.6B": SMALL, "EAGLE-3": EAGLE3, "n-граммы": None}


def step(model: Model, sequences: int, tokens: int = 1, share: float = 1.0) -> tuple[float, float]:
    """Миллисекунды на вычисления и на чтение памяти. share: достижимая доля скорости вычислений."""
    operations = sequences * tokens * (model.operations + model.attention * CACHED)
    read = model.step_bytes + sequences * CACHED * model.cache_bytes
    return 1000 * operations / (OPERATIONS * share), 1000 * read / BANDWIDTH


def round_ms(draft: Model | None, sequences: int, depth: int, share: float = 1.0) -> float:
    drafting = depth * max(step(draft, sequences, share=share)) if draft else 0.0
    return drafting + max(step(TARGET, sequences, depth + 1, share))


def expected_tokens(alpha: float, depth: int) -> float:
    return sum(alpha**i for i in range(depth + 1))


def speedup(draft: Model | None, sequences: int, alpha: float, depth: int, share: float = 1.0) -> float:
    return max(step(TARGET, sequences, share=share)) * expected_tokens(alpha, depth) / round_ms(draft, sequences, depth, share)


def cache_tokens(draft: Model | None) -> float:
    """Сколько токенов помещается в кэш, если каждый хранят обе модели."""
    if draft is None:
        return CACHE_MEMORY / TARGET.cache_bytes
    return (CACHE_MEMORY - draft.file_bytes) / (TARGET.cache_bytes + draft.cache_bytes)


def alpha_for(tokens: float, depth: int) -> float:
    """Доля приёма, при которой проход даёт в среднем столько токенов."""
    low, high = 0.0, 1.0
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if expected_tokens(middle, depth) < tokens else (low, middle)
    return high


def rounds(alpha: float, depth: int, tokens: int) -> float:
    """Среднее число проходов, за которое появятся ещё tokens токенов."""
    if tokens <= 0:
        return 0.0
    chances = [alpha**i * (1 - alpha) for i in range(depth)] + [alpha**depth]
    return 1 + sum(chance * rounds(alpha, depth, tokens - i) for i, chance in enumerate(chances, start=1))


if __name__ == "__main__":
    for depth in (1, 2, 4, 8):
        print(f"глубина {depth}, токенов за раунд и доля принятых: " + ", ".join(
            f"α {a:.1f} → {expected_tokens(a, depth):.2f} ({(expected_tokens(a, depth) - 1) / depth:.0%})" for a in (0.5, 0.7, 0.9)))
    print("глубина 4, выигрыш при α 0.5, 0.7, 0.9")
    for sequences in (1, 3, 8, 16, 32, 64):
        usual, passed = max(step(TARGET, sequences)), round_ms(SMALL, sequences, 4)
        gains = ", ".join(f"{speedup(SMALL, sequences, a, 4):.2f}" for a in (0.5, 0.7, 0.9))
        print(f"  n={sequences}: шаг {usual:.1f} ms, черновик {passed - max(step(TARGET, sequences, 5)):.1f} ms, "
              f"раунд {passed:.1f} ms, {gains}, без выигрыша при α {alpha_for(passed / usual, 4):.2f}")
    most = int(cache_tokens(SMALL) // CACHED)             # больше запросов не помещается в кэш
    for a in (0.5, 0.7, 0.9):
        last = max(n for n in range(1, most + 1) if speedup(SMALL, n, a, 4) > 1)
        print(f"α {a:.1f}: выигрыш есть до {last} последовательностей из {most}")
    print(f"Qwen3 8B: {TARGET.cache_bytes // 1_024} КиБ на токен")
    for name, draft in DRAFTS.items():
        tokens = cache_tokens(draft)
        row = ", ".join(f"{speedup(draft, n, 0.6, 3):.2f}" for n in (3, 16, 64))
        print(f"{name}: " + (f"{draft.file_bytes / 1e9:.2f} GB, {draft.cache_bytes // 1_024} КиБ на токен, " if draft else "") +
              f"кэша хватает на {tokens:,.0f} токенов, {tokens // 4_096:.0f} × 4096; выигрыш при α 0.6: {row}")
    for sequences, depth in ((16, 0), (16, 4), (64, 0), (64, 4)):
        compute, memory = step(TARGET, sequences, depth + 1)
        print(f"n={sequences}, глубина {depth}: вычисления {compute:.1f} ms, память {memory:.1f} ms, {compute / memory:.0%}")
    for share in (1.0, 0.2):
        row = ", ".join(f"{speedup(None, n, 0.3, 8, share):.2f}" for n in (3, 16, 32, 64))
        print(f"n-граммы, глубина 8, α 0.3, доля скорости вычислений {share:.0%}: {row}")
    for use, card in {"код": (1.72, 2.17, 2.39, 2.59), "резюме": (1.62, 1.96, 2.13, 2.24)}.items():
        print(f"EAGLE-3, {use}: α " + ", ".join(f"{alpha_for(tokens, k):.2f}" for k, tokens in enumerate(card, start=1)))
    usual = max(step(TARGET, 3))
    print(f"пять интервалов, n=3: {5 * usual:.0f} ms, {5 * usual / 800:.0%} от 800 ms")
    for name, a, depth in (("Qwen3 0.6B", 0.5, 4), ("Qwen3 0.6B", 0.7, 4), ("Qwen3 0.6B", 0.9, 4), ("EAGLE-3", 0.6, 3)):
        phrase = rounds(a, depth, 5) * round_ms(DRAFTS[name], 3, depth)
        print(f"фраза, {name}, α {a:.1f}: {5 * usual:.0f} ms → {phrase:.0f} ms, экономия {5 * usual - phrase:.0f} ms, {(5 * usual - phrase) / 800:.1%} от 800 ms")
    print(f"prefill черновой модели добавляет {440_401_920 / 6_945_767_424:.0%} операций")
    slower = 864 / 300                    # память NVIDIA L4 медленнее, чем у L40S
    passed = slower * round_ms(SMALL, 3, 4)
    print(f"L4, n=3: {slower * usual:.1f} ms, α 0.7: {passed / expected_tokens(0.7, 4):.1f} ms, 20 ms при α {alpha_for(passed / 20, 4):.2f}")
    laptop = 400e9                        # Apple M3 Max, байты в секунду
    for n in (1, 4):
        base = 1000 * (4_671_766_528 + n * 640 * 147_456) / laptop
        passed = base + 3 * 1000 * (639_446_688 + n * 640 * 114_688) / laptop
        print(f"M3 Max, n={n}: шаг {base:.1f} ms, раунд {passed:.1f} ms, выигрыш "
              + ", ".join(f"{base * expected_tokens(a, 3) / passed:.2f}" for a in (0.3, 0.5, 0.7, 0.9)))
    assert abs(alpha_for(expected_tokens(0.7, 4), 4) - 0.7) < 1e-9
