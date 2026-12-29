"""A model of a server with continuous batching under open-loop load."""
import math
import random
from itertools import pairwise
from statistics import NormalDist, fmean

STEP, PER_SEQUENCE, PER_TOKEN = 8.0, 0.25, 0.04   # ms: a step, a sequence in it, a prefill token
PROMPT, ANSWER, PLACES = 1_200, 40, 16            # request tokens, answer tokens, places in the batch


def serve(arrivals: list[float]) -> list[list[float]]:
    """The time at which every token of every request appears, ms."""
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
    """The ranks of two observations that enclose the quantile q with the given probability."""
    tail, below, low, k = (1 - confidence) / 2, 0.0, 0, -1
    while below < 1 - tail:                       # below: the probability that at most k of n lie under q
        k += 1
        below += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                          + k * math.log(q) + (n - k) * math.log(1 - q))
        low = k + 1 if below <= tail else low
    return low, k + 1                             # rank n + 1: there is no upper bound


def for_margin(q: float, margin: float, confidence: float) -> int:
    """How many requests make the share q known to within margin."""
    return round(NormalDist().inv_cdf((1 + confidence) / 2) ** 2 * q * (1 - q) / margin ** 2)


if __name__ == "__main__":
    for rate in (4, 8):
        for name, sample in metrics(rate, 6_000).items():
            print(f"{rate} requests/s, {name}: mean = {fmean(sample):.1f}, p50 = {percentile(sample, 0.5):.1f}, "
                  f"p99 = {percentile(sample, 0.99):.1f} ms")
    print(f"a step takes {STEP:g} ms and {PER_SEQUENCE} ms per sequence, the prefill of a request {PER_TOKEN * PROMPT:.0f} ms")
    alone = STEP + PER_SEQUENCE + PER_TOKEN * PROMPT
    capacity = 1000 / (PER_TOKEN * PROMPT + ANSWER * (STEP + PER_SEQUENCE * PLACES) / PLACES)
    print(f"TTFT of a lone request {alone:.2f} ms, limit {capacity:.1f} requests/s")
    for load in (0.25, 0.5, 0.75, 0.9, 1.1):
        sample = metrics(load * capacity, 3_000)["TTFT"]
        p50, p99 = percentile(sample, 0.5) / alone, percentile(sample, 0.99) / alone
        print(f"load {load:.0%}: p50 TTFT is {p50:.1f} times and p99 is {p99:.1f} times that of a lone request")
    smallest = next(n for n in range(1, 1000) if ranks(n, 0.99)[1] <= n)
    print(f"a two-sided interval for p99 exists from {smallest} requests")
    for n in (400, 1_000, 3_000, 10_000):
        (low, high), sample = ranks(n, 0.99), metrics(4, n)["TTFT"]
        print(f"{n} requests: ranks {low} and {high}, p99 TTFT = {percentile(sample, 0.99):.0f} ms, "
              f"interval from {sample[low - 1]:.0f} to {sample[high - 1]:.0f} ms")
    low, high = ranks(1_000, 0.99)
    for rate in (4, 10):                          # short tests against a long one
        true = percentile(metrics(rate, 30_000, seed=100)["TTFT"], 0.99)
        short = [metrics(rate, 1_000, seed)["TTFT"] for seed in range(100)]
        tails, hits = [percentile(s, 0.99) for s in short], sum(s[low - 1] <= true <= s[high - 1] for s in short)
        print(f"{rate} requests/s, 100 tests: p99 from {min(tails):.0f} to {max(tails):.0f} ms, "
              f"the interval is right in {hits} of 100")
    print(f"a share of 99% to within 0.5 points with probability 95%: {for_margin(0.99, 0.005, 0.95)}")
    print(f"a share of 99% to within 0.05 points with probability 99%: {for_margin(0.99, 0.0005, 0.99)}")
