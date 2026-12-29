"""The sending schedule: the intervals between requests follow a gamma distribution."""
import random
from collections import Counter
from statistics import fmean, pstdev


def schedule(rate: float, requests: int, burstiness: float = 1.0, seed: int = 0) -> list[float]:
    """Sending times in seconds. With burstiness = 1 the process is Poisson."""
    rng, now, moments = random.Random(seed), 0.0, []
    for _ in range(requests):
        now += rng.gammavariate(burstiness, 1 / (rate * burstiness))
        moments.append(now)
    scale = requests / rate / now                 # the schedule lasts exactly requests / rate
    return [m * scale for m in moments]


def variation(moments: list[float]) -> float:
    """The coefficient of variation of the intervals: standard deviation over mean."""
    gaps = [b - a for a, b in zip([0.0, *moments], moments)]
    return pstdev(gaps) / fmean(gaps)


if __name__ == "__main__":
    rate, requests = 4, 24_000                    # 100 minutes at 4 requests per second
    print(f"mean rate {rate} requests/s")
    for burstiness in (10, 1, 0.5, 0.25):
        moments = schedule(rate, requests, burstiness)
        seconds = Counter(int(m) for m in moments)
        crowded = sum(n >= 2 * rate for n in seconds.values()) / (requests / rate)
        cv = variation(moments)
        print(f"burstiness {burstiness}: CV {cv:.2f} (theory {burstiness ** -0.5:.2f}), "
              f"at least {2 * rate} requests in {crowded:.1%} of the seconds, maximum {max(seconds.values())}")
        assert abs(cv * burstiness ** 0.5 - 1) < 0.05
    assert schedule(rate, 100) == schedule(rate, 100)   # one seed gives one and the same schedule
