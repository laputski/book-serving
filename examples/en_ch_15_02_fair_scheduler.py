"""A queue for each business unit and virtual counters: the unit that has received least goes next."""
import heapq
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # ms, the step model of Chapter 6
CARDS, PLACES, BUDGET, LIMIT = 8, 24, 2_048, 1_024            # the fleet and the server settings of Orion
CACHE = 1_341 * 64                                            # tokens of KV cache on a card, Chapter 7
SHARED = 450 + 1_100 + 650 + 1_700 + 1_800                    # the shared beginnings of the five units stay cached
# Cost of a token in card time, ms: an answer token also carries a share of the constant step time.
INPUT, OUTPUT = PER_TOKEN, STEP / PLACES + PER_SEQUENCE
# Assumption, Chapters 7 and 11: prompt tokens outside the cache, answer tokens.
UNITS = {"consumer": (150, 80), "enterprise": (400, 250), "home internet": (250, 120),
         "wholesale": (800, 400), "network operations": (4_200, 300)}
NOISY, SECOND = "network operations", "wholesale"
RATE, LENGTH = 1.0, 240               # assumptions: requests/s of each unit, length of the run, s
START, SPREAD, LOGS = 60, 10, 400     # assumption: at 60 s, 400 logs arrive within 10 s


@dataclass(eq=False)
class Request:
    unit: str
    arrived: float
    left: int = 0                     # prefill still to be done
    first: float = 0.0
    finished: float = 0.0

    def __post_init__(self) -> None:
        self.left, self.answer = UNITS[self.unit]
        self.size = self.left + self.answer                   # cache space beyond the shared beginning


class Fifo:
    """One queue in order of arrival; the account is kept only for comparison."""

    def __init__(self) -> None:
        self.waiting: dict[str, deque[Request]] = {unit: deque() for unit in UNITS}
        self.service = defaultdict[str, float](float)         # card time received, ms

    def push(self, r: Request) -> None:
        self.waiting[r.unit].append(r)

    def choose(self) -> str | None:
        """The unit whose request goes next."""
        waiting = [u for u, q in self.waiting.items() if q]
        return min(waiting, key=lambda u: self.waiting[u][0].arrived, default=None)

    def charge(self, unit: str, cost: float) -> None:
        self.service[unit] += cost


class Fair(Fifo):
    """Virtual Token Counter: the smallest counter among the units with waiting requests."""

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        super().__init__()
        self.weights = weights or {}
        self.counter = dict.fromkeys(UNITS, 0.0)
        self.last = NOISY                                     # who was served last

    def push(self, r: Request) -> None:
        if not self.waiting[r.unit]:                          # the unit is back: idle time earns no credit
            others = [self.counter[u] for u, q in self.waiting.items() if q]
            level = min(others) if others else self.counter[self.last]
            self.counter[r.unit] = max(self.counter[r.unit], level)
        super().push(r)

    def choose(self) -> str | None:
        waiting = [u for u, q in self.waiting.items() if q]
        return min(waiting, key=lambda u: self.counter[u], default=None)

    def charge(self, unit: str, cost: float) -> None:
        super().charge(unit, cost)
        self.counter[unit] += cost / self.weights.get(unit, 1.0)
        self.last = unit


class Card:
    def __init__(self) -> None:
        self.joining: list[Request] = []                      # prefill not finished
        self.answering: Counter[str] = Counter()
        self.steps, self.used, self.busy = 0, SHARED, False
        self.ends: defaultdict[int, list[Request]] = defaultdict(list)    # number of the last step

    def step(self, queue: Fifo) -> float:
        """Requests in progress first, then those the queue chooses while budget, places and cache last."""
        left = BUDGET - self.answering.total()
        prefill = 0

        def compute(r: Request) -> None:
            nonlocal left, prefill
            part = min(r.left, left, LIMIT)
            r.left, left, prefill = r.left - part, left - part, prefill + part

        for r in self.joining:
            compute(r)
        while left > 0 and len(self.joining) + self.answering.total() < PLACES and (unit := queue.choose()):
            r = queue.waiting[unit][0]
            if self.used + r.size > CACHE:
                break
            queue.waiting[unit].popleft()
            queue.charge(unit, INPUT * r.left)                # prefill is charged at admission
            self.used += r.size
            self.joining.append(r)
            compute(r)
        for unit, count in self.answering.items():
            queue.charge(unit, OUTPUT * count)                # each step gives every answer one token
        running = len(self.joining) + self.answering.total()
        return STEP + PER_SEQUENCE * running + PER_TOKEN * prefill if running else 0.0

    def finish_step(self, now: float) -> list[Request]:
        self.steps += 1
        ended = self.ends.pop(self.steps, [])
        for r in ended:
            r.finished, self.used = now, self.used - r.size
            self.answering[r.unit] -= 1
        for r in [r for r in self.joining if r.left == 0]:    # the step produced the first token
            r.first = now
            self.joining.remove(r)
            self.answering[r.unit] += 1
            self.ends[self.steps + r.answer - 1].append(r)
        self.answering = +self.answering
        return ended


def load(units: list[str], bursts: dict[str, int]) -> list[Request]:
    """The steady stream of each unit and the bursts; the stream of a unit does not depend on the others."""
    requests = []
    rng = random.Random(15)
    for unit in UNITS:
        now = rng.expovariate(RATE)
        while now < LENGTH:
            requests += [Request(unit, now * 1_000)] if unit in units else []
            now += rng.expovariate(RATE)
    for unit, count in bursts.items():
        requests += [Request(unit, (START + SPREAD * i / count) * 1_000) for i in range(count)]
    return sorted(requests, key=lambda r: r.arrived)


def simulate[Q: Fifo](queue: Q, requests: list[Request], count: int = CARDS,
                      until: float = 1e9) -> tuple[list[Request], Q]:
    cards = [Card() for _ in range(count)]
    events: list[tuple[float, int, Request | Card]] = [(r.arrived, i, r) for i, r in enumerate(requests)]
    number = len(events)
    while events and events[0][0] <= until * 1_000:
        now, _, item = heapq.heappop(events)
        if isinstance(item, Request):
            queue.push(item)
            card = min(cards, key=lambda c: c.busy)           # an idle card if there is one
            if card.busy:
                continue
        else:
            card = item
            card.finish_step(now)
        duration = card.step(queue)
        card.busy = duration > 0
        if card.busy:
            heapq.heappush(events, (now + duration, number := number + 1, card))
    return [r for r in requests if r.finished], queue


def quality(done: list[Request], unit: str) -> tuple[float, float, float]:
    """Mean and largest TTFT in seconds and mean TPOT in ms for the first minute of the burst."""
    seen = [r for r in done if r.unit == unit and START <= r.arrived / 1_000 < START + 60]
    waits = [(r.first - r.arrived) / 1_000 for r in seen]
    return sum(waits) / len(waits), max(waits), sum((r.finished - r.first) / (r.answer - 1) for r in seen) / len(seen)


def last_log(done: list[Request]) -> float:
    return max(r.first for r in done if r.unit == NOISY and r.arrived < (START + SPREAD) * 1_000) / 1_000 - START


if __name__ == "__main__":
    print(f"cost of a token: prompt {INPUT:.4f} ms, answer {OUTPUT:.2f} ms, ratio {OUTPUT / INPUT:.0f}")
    for unit, (prompt, answer) in UNITS.items():
        print(f"{unit}: a request costs {INPUT * prompt + OUTPUT * answer:,.0f} ms of card time, "
              f"with weights 1 and 2 {prompt + 2 * answer:,}")
    units = list(UNITS)
    quiet = [u for u in units if u != NOISY]
    calm = simulate(Fifo(), load(units, {}))[0]
    fifo = simulate(Fifo(), load(units, {NOISY: LOGS}))[0]
    fair = simulate(Fair(), load(units, {NOISY: LOGS}))[0]
    pools = {k: simulate(Fifo(), load(quiet, {}), CARDS - k)[0] + simulate(Fifo(), load([NOISY], {NOISY: LOGS}), k)[0]
             for k in (2, 3)}
    for title, done in (("no burst", calm), ("one queue", fifo), ("counters", fair),
                        *((f"separate {k} cards", done) for k, done in pools.items())):
        print(f"{title}:")
        for unit in units:
            mean, top, pace = quality(done, unit)
            print(f"  {unit}: TTFT {mean:.2f} s, largest {top:.2f} s, TPOT {pace:.0f} ms")
        if done is not calm:
            print(f"  the last log got its first token after {last_log(done):.0f} s")
    assert all(quality(fair, u)[0] < 1 < 30 < quality(fifo, u)[0] for u in quiet)
    for title, queue in (("one queue", Fifo()), ("counters", Fair())):
        q = simulate(queue, load(units, {NOISY: LOGS}), until=START + 18)[1]
        print(f"after 18 s, {title}: waiting " + ", ".join(f"{u} {len(w)}" for u, w in q.waiting.items()))
        if isinstance(q, Fair):
            low = min(q.counter.values())
            print(f"  the next unit is {q.choose()}, counters above the smallest: "
                  + ", ".join(f"{u} {(c - low) / 1_000:.2f} s" for u, c in q.counter.items()))
    both = load(units, {NOISY: LOGS, SECOND: LOGS})
    for weight in (1.0, 2.0):
        got: dict[int, dict[str, float]] = {}
        gaps = []
        for moment in range(0, 121, 15):                      # card time received by each moment
            again = [Request(r.unit, r.arrived) for r in both]
            got[moment] = dict(simulate(Fair({NOISY: weight}), again, until=START + moment)[1].service)
            one, two = ((got[moment][u] - got[0][u]) / 1_000 for u in (NOISY, SECOND))
            gaps.append(abs(one / weight - two))
            if moment == 90:
                print(f"two bursts, weight {weight:.0f} : 1, card time in 90 s: {NOISY} {one:.0f} s, "
                      f"{SECOND} {two:.0f} s, ratio {one / two:.2f}")
        print(f"  largest gap after weighting in 120 s: {max(gaps):.0f} s")
