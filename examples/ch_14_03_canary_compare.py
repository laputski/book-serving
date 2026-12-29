"""Сколько запросов нужно пробному выпуску и чем опасны частые проверки."""
from math import ceil, sqrt
from random import Random
from statistics import NormalDist

RATE = 3.0                       # запросов/с на всю линию
HEALTHY = 0.996                  # доля своевременных ответов прежней версии
ALPHA, POWER = 0.05, 0.80        # ложная тревога и вероятность заметить ухудшение


def needed(worse: float, weight: float) -> int:
    """Запросов к новой версии, чтобы заметить падение доли до worse."""
    z = NormalDist().inv_cdf(1 - ALPHA) + NormalDist().inv_cdf(POWER)
    ratio = (1 - weight) / weight
    variance = worse * (1 - worse) + HEALTHY * (1 - HEALTHY) / ratio
    return ceil(z**2 * variance / (HEALTHY - worse) ** 2)


def score(late_new: int, n_new: int, late_old: int, n_old: int) -> float:
    """Насколько доля опозданий новой версии выше, в стандартных ошибках."""
    pooled = (late_new + late_old) / (n_new + n_old)
    error = sqrt(pooled * (1 - pooled) * (1 / n_new + 1 / n_old))
    return (late_new / n_new - late_old / n_old) / error if error else 0.0


def looks(share_new: float, checks: int, size: int, rng: Random) -> list[float]:
    """Значения критерия после каждой проверки; прежняя версия получает вдвое больше."""
    late_new = late_old = 0
    result = []
    for i in range(1, checks + 1):
        late_new += rng.binomialvariate(size, 1 - share_new)
        late_old += rng.binomialvariate(2 * size, 1 - HEALTHY)
        result.append(score(late_new, i * size, late_old, 2 * i * size))
    return result


if __name__ == "__main__":
    print("доля новой, %  вес, %  запросов к новой  время, мин  опоздавших сверх нормы")
    for worse in (0.98, 0.99, 0.994):
        for weight in (0.10, 1 / 3):
            n = needed(worse, weight)
            print(f"{100 * worse:8.1f} {100 * weight:8.0f} {n:10d} {n / (RATE * weight) / 60:10.0f} "
                  f"{n * (HEALTHY - worse):8.0f}")

    rng, checks, size = Random(14), 20, 100
    limit = NormalDist().inv_cdf(1 - ALPHA)
    same = [looks(HEALTHY, checks, size, rng) for _ in range(4000)]
    worse_runs = [looks(0.99, checks, size, rng) for _ in range(4000)]
    strict = sorted(max(run) for run in same)[ceil((1 - ALPHA) * len(same))]

    def alarms(runs: list[list[float]], bound: float, only_last: bool) -> float:
        return 100 * sum((run[-1] if only_last else max(run)) > bound for run in runs) / len(runs)

    once, often = alarms(same, limit, True), alarms(same, limit, False)
    print(f"версии одинаковы, порог {limit:.2f}: одна проверка {once:.1f} %, "
          f"{checks} проверок {often:.1f} % ложных откатов")
    print(f"одна проверка замечает падение до 99 % в {alarms(worse_runs, limit, True):.0f} %")
    print(f"порог {strict:.2f}: {checks} проверок {alarms(same, strict, False):.1f} % ложных, "
          f"падение до 99 % замечено в {alarms(worse_runs, strict, False):.0f} %")
    assert needed(0.99, 1 / 3) / (RATE / 3) < needed(0.99, 0.10) / (RATE * 0.10)
    assert once < 7 and often > 3 * ALPHA * 100
    assert alarms(same, strict, False) <= 100 * ALPHA
