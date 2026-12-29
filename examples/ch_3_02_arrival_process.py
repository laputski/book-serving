"""Расписание отправки: интервалы между запросами подчиняются гамма-распределению."""
import random
from collections import Counter
from statistics import fmean, pstdev


def schedule(rate: float, requests: int, burstiness: float = 1.0, seed: int = 0) -> list[float]:
    """Моменты отправки в секундах. При burstiness = 1 поток пуассоновский."""
    rng, now, moments = random.Random(seed), 0.0, []
    for _ in range(requests):
        now += rng.gammavariate(burstiness, 1 / (rate * burstiness))
        moments.append(now)
    scale = requests / rate / now                 # расписание длится ровно requests / rate
    return [m * scale for m in moments]


def variation(moments: list[float]) -> float:
    """Коэффициент вариации интервалов: отношение стандартного отклонения к среднему."""
    gaps = [b - a for a, b in zip([0.0, *moments], moments)]
    return pstdev(gaps) / fmean(gaps)


if __name__ == "__main__":
    rate, requests = 4, 24_000                    # 100 минут по 4 запроса в секунду
    print(f"средняя частота {rate} запроса/с")
    for burstiness in (10, 1, 0.5, 0.25):
        moments = schedule(rate, requests, burstiness)
        seconds = Counter(int(m) for m in moments)
        crowded = sum(n >= 2 * rate for n in seconds.values()) / (requests / rate)
        cv = variation(moments)
        print(f"burstiness {burstiness}: CV {cv:.2f} (теория {burstiness ** -0.5:.2f}), "
              f"не менее {2 * rate} запросов в {crowded:.1%} секунд, максимум {max(seconds.values())}")
        assert abs(cv * burstiness ** 0.5 - 1) < 0.05
    assert schedule(rate, 100) == schedule(rate, 100)   # одно зерно даёт одно и то же расписание
