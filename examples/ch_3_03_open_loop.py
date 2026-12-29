"""Модель сервера с непрерывным батчингом под нагрузкой открытого цикла."""
import math
import random
from itertools import pairwise
from statistics import NormalDist, fmean

STEP, PER_SEQUENCE, PER_TOKEN = 8.0, 0.25, 0.04   # мс: шаг, последовательность в нём, токен prefill
PROMPT, ANSWER, PLACES = 1_200, 40, 16            # токены запроса, токены ответа, места в батче


def serve(arrivals: list[float]) -> list[list[float]]:
    """Время появления каждого токена каждого запроса, мс."""
    tokens: list[list[float]] = [[] for _ in arrivals]
    now, coming, waiting, running = 0.0, 0, list[int](), list[int]()
    while coming < len(arrivals) or waiting or running:
        if not waiting and not running:
            now = max(now, arrivals[coming])
        while coming < len(arrivals) and arrivals[coming] <= now:
            waiting.append(coming)
            coming += 1
        admitted = waiting[:PLACES - len(running)]
        del waiting[:len(admitted)]
        running += admitted
        now += STEP + PER_SEQUENCE * len(running) + PER_TOKEN * PROMPT * len(admitted)
        for r in running:
            tokens[r].append(now)
        running = [r for r in running if len(tokens[r]) < ANSWER]
    return tokens


def metrics(rate: float, requests: int, seed: int = 1) -> dict[str, list[float]]:
    rng, now, arrivals = random.Random(seed), 0.0, []
    for _ in range(requests):
        now += rng.expovariate(rate / 1000)
        arrivals.append(now)
    tokens = serve(arrivals)
    return {"TTFT": sorted(t[0] - a for t, a in zip(tokens, arrivals)),
            "TPOT": sorted((t[-1] - t[0]) / (len(t) - 1) for t in tokens),
            "ITL": sorted(b - a for t in tokens for a, b in pairwise(t))}


def percentile(ordered: list[float], q: float) -> float:
    return ordered[math.ceil(q * len(ordered)) - 1]


def ranks(n: int, q: float, confidence: float = 0.95) -> tuple[int, int]:
    """Номера наблюдений, между которыми квантиль q лежит с заданной вероятностью."""
    tail, below, low, k = (1 - confidence) / 2, 0.0, 0, -1
    while below < 1 - tail:                       # below: вероятность, что ниже q лежит не более k из n
        k += 1
        below += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                          + k * math.log(q) + (n - k) * math.log(1 - q))
        low = k + 1 if below <= tail else low
    return low, k + 1                             # номер n + 1: верхней границы нет


def for_margin(q: float, margin: float, confidence: float) -> int:
    """Сколько запросов нужно, чтобы доля q была известна с погрешностью margin."""
    return round(NormalDist().inv_cdf((1 + confidence) / 2) ** 2 * q * (1 - q) / margin ** 2)


if __name__ == "__main__":
    for rate in (4, 8):
        for name, sample in metrics(rate, 6_000).items():
            print(f"{rate} запросов/с, {name}: среднее = {fmean(sample):.1f}, p50 = {percentile(sample, 0.5):.1f}, "
                  f"p99 = {percentile(sample, 0.99):.1f} мс")
    print(f"шаг {STEP:g} мс и ещё {PER_SEQUENCE} мс на последовательность, prefill запроса {PER_TOKEN * PROMPT:.0f} мс")
    alone = STEP + PER_SEQUENCE + PER_TOKEN * PROMPT
    capacity = 1000 / (PER_TOKEN * PROMPT + ANSWER * (STEP + PER_SEQUENCE * PLACES) / PLACES)
    print(f"TTFT одиночного запроса {alone:.2f} мс, предел {capacity:.1f} запроса/с")
    for load in (0.25, 0.5, 0.75, 0.9, 1.1):
        sample = metrics(load * capacity, 3_000)["TTFT"]
        p50, p99 = percentile(sample, 0.5) / alone, percentile(sample, 0.99) / alone
        print(f"загрузка {load:.0%}: p50 TTFT в {p50:.1f} раза и p99 в {p99:.1f} раза больше, чем у одиночного")
    smallest = next(n for n in range(1, 1000) if ranks(n, 0.99)[1] <= n)
    print(f"двусторонний интервал для p99 существует начиная с {smallest} запросов")
    for n in (400, 1_000, 3_000, 10_000):
        (low, high), sample = ranks(n, 0.99), metrics(4, n)["TTFT"]
        print(f"{n} запросов: номера {low} и {high}, p99 TTFT = {percentile(sample, 0.99):.0f} мс, "
              f"интервал от {sample[low - 1]:.0f} до {sample[high - 1]:.0f} мс")
    low, high = ranks(1_000, 0.99)
    for rate in (4, 10):                          # сверка коротких испытаний с длинным
        true = percentile(metrics(rate, 30_000, seed=100)["TTFT"], 0.99)
        short = [metrics(rate, 1_000, seed)["TTFT"] for seed in range(100)]
        tails, hits = [percentile(s, 0.99) for s in short], sum(s[low - 1] <= true <= s[high - 1] for s in short)
        print(f"{rate} запросов/с, 100 испытаний: p99 от {min(tails):.0f} до {max(tails):.0f} мс, "
              f"интервал верен в {hits} из 100")
    print(f"доля 99 % с погрешностью 0,5 пункта и вероятностью 95 %: {for_margin(0.99, 0.005, 0.95)}")
    print(f"доля 99 % с погрешностью 0,05 пункта и вероятностью 99 %: {for_margin(0.99, 0.0005, 0.99)}")
