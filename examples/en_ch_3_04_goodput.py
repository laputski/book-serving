"""The saturation curve and the goodput of the server in open_loop.py."""
import random

STEP, PER_SEQUENCE, PREFILL = 8.0, 0.25, 48.0     # ms: a step, a sequence in it, the prefill of a request
ANSWER, PLACES = 40, 16                           # tokens in the answer, places in the batch
TTFT, TPOT, GOAL = 200.0, 20.0, 0.99              # limits of a request in ms and the target share
PHRASE = 6                                        # tokens in the first phrase of the answer


def serve(arrivals: list[float]) -> tuple[list[tuple[float, float]], float]:
    """TTFT and TPOT of every request in ms and the time the work ends."""
    done, first, running = [(0.0, 0.0)] * len(arrivals), dict[int, float](), dict[int, int]()
    now, following = 0.0, 0
    while following < len(arrivals) or running:
        if not running:
            now = max(now, arrivals[following])
        admitted = 0
        while following < len(arrivals) and arrivals[following] <= now and len(running) < PLACES:
            running[following] = ANSWER
            following, admitted = following + 1, admitted + 1
        now += STEP + PER_SEQUENCE * len(running) + PREFILL * admitted
        for r in list(running):
            first.setdefault(r, now)
            running[r] -= 1
            if not running[r]:
                del running[r]
                done[r] = first[r] - arrivals[r], (now - first[r]) / (ANSWER - 1)
    return done, now


def run(rate: float, burstiness: float = 1.0, requests: int = 10_000) -> tuple[float, float, float]:
    """Served per second, goodput, the share of requests within both limits."""
    rng, now, arrivals = random.Random(1), 0.0, []
    for _ in range(requests):
        now += rng.gammavariate(burstiness, 1000 / (rate * burstiness))
        arrivals.append(now)
    scale = 1000 * requests / rate / now
    done, end = serve([a * scale for a in arrivals])
    good = sum(ttft <= TTFT and tpot <= TPOT for ttft, tpot in done)
    return 1000 * requests / end, 1000 * good / end, good / requests


if __name__ == "__main__":
    print(f"the first phrase: {TTFT:.0f} + {PHRASE - 1} × {TPOT:.0f} = {TTFT + (PHRASE - 1) * TPOT:.0f} ms")
    print(f"60 calls, a turn every 20 s: {60 / 20:.0f} requests/s")
    print(f"a TPOT of {TPOT:.0f} ms by the formula of guidellm: {(TTFT + (ANSWER - 1) * TPOT) / ANSWER} ms")
    curve = {rate: run(rate) for rate in range(1, 15)}
    for rate, (served, good, share) in curve.items():
        print(f"{rate} requests/s: served {served:.2f}, goodput {good:.2f}, share {share:.1%}")
    highest = max(rate for rate, (_, _, share) in curve.items() if share >= GOAL)
    print(f"highest rate with a share of at least {GOAL:.0%}: {highest} requests/s")
    for mean, burstiness in ((3, 0.25), (1.5, 0.25), (1.5, 1)):
        print(f"{mean} requests/s at burstiness {burstiness}: share {run(mean, burstiness)[2]:.1%}")
    for share in (0.99, 0.95):
        print(f"share {share:.0%}: {share ** 10:.1%} of calls with 10 turns have no late answer")
    assert curve[14][0] > 2 * curve[14][1]
