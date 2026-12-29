"""One queue for the whole fleet: a burst from one business unit delays all the others."""
import heapq
import random
from collections import defaultdict, deque
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # ms, the step model of Chapter 6
CARDS, PLACES, BUDGET, LIMIT = 8, 24, 2_048, 1_024            # the fleet and the server settings of Orion
CACHE = 1_341 * 64                                            # tokens of KV cache on a card, Chapter 7
SHARED = 450 + 1_100 + 650 + 1_700 + 1_800                    # the shared beginnings of the five units stay cached
# Assumption, Chapters 7 and 11: prompt tokens outside the cache, answer tokens.
UNITS = {"consumer": (150, 80), "enterprise": (400, 250), "home internet": (250, 120),
         "wholesale": (800, 400), "network operations": (4_200, 300)}
NOISY = "network operations"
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


class Card:
    def __init__(self) -> None:
        self.joining: list[Request] = []                      # prefill not finished
        self.answering, self.steps, self.used = 0, 0, SHARED
        self.ends: defaultdict[int, list[Request]] = defaultdict(list)    # number of the last step
        self.busy = False

    def step(self, queue: deque[Request]) -> float:
        """Requests in progress first, then new ones from the queue while budget, places and cache last."""
        left = BUDGET - self.answering
        prefill = 0

        def compute(r: Request) -> None:
            nonlocal left, prefill
            part = min(r.left, left, LIMIT)
            r.left, left, prefill = r.left - part, left - part, prefill + part

        for r in self.joining:
            compute(r)
        while (queue and left > 0 and len(self.joining) + self.answering < PLACES
               and self.used + queue[0].size <= CACHE):
            r = queue.popleft()                               # always the oldest request
            self.used += r.size
            self.joining.append(r)
            compute(r)
        running = len(self.joining) + self.answering
        return STEP + PER_SEQUENCE * running + PER_TOKEN * prefill if running else 0.0

    def finish_step(self, now: float) -> list[Request]:
        self.steps += 1
        ended = self.ends.pop(self.steps, [])
        for r in ended:
            r.finished, self.used = now, self.used - r.size
        ready = [r for r in self.joining if r.left == 0]
        self.joining = [r for r in self.joining if r.left > 0]
        self.answering += len(ready) - len(ended)
        for r in ready:                                       # the step produced the first token
            r.first = now
            self.ends[self.steps + r.answer - 1].append(r)
        return ended


def load(logs: int) -> list[Request]:
    rng = random.Random(15)
    requests = []
    for unit in UNITS:
        now = rng.expovariate(RATE)
        while now < LENGTH:
            requests.append(Request(unit, now * 1_000))
            now += rng.expovariate(RATE)
    requests += [Request(NOISY, (START + SPREAD * i / logs) * 1_000) for i in range(logs)]
    return sorted(requests, key=lambda r: r.arrived)


def simulate(requests: list[Request]) -> list[Request]:
    cards = [Card() for _ in range(CARDS)]
    queue: deque[Request] = deque()
    events: list[tuple[float, int, Request | Card]] = [(r.arrived, i, r) for i, r in enumerate(requests)]
    number = len(events)
    done: list[Request] = []
    while events:
        now, _, item = heapq.heappop(events)
        if isinstance(item, Request):
            queue.append(item)
            card = min(cards, key=lambda c: c.busy)           # an idle card if there is one
            if card.busy:
                continue
        else:
            card = item
            done += card.finish_step(now)
        duration = card.step(queue)
        card.busy = duration > 0
        if card.busy:
            heapq.heappush(events, (now + duration, number := number + 1, card))
    return done


def ttft(done: list[Request], unit: str) -> tuple[float, float]:
    """Mean and largest TTFT in seconds for requests of the first minute after the burst begins."""
    waits = [(r.first - r.arrived) / 1_000 for r in done
             if r.unit == unit and START <= r.arrived / 1_000 < START + 60]
    return sum(waits) / len(waits), max(waits)


if __name__ == "__main__":
    print(f"assumptions: {RATE:.0f} request/s per unit; from second {START}, {LOGS} logs arrive within {SPREAD} s")
    calm, burst = simulate(load(0)), simulate(load(LOGS))
    for unit in UNITS:
        (mean, top), (slow, worst) = ttft(calm, unit), ttft(burst, unit)
        print(f"{unit}: TTFT without the burst {mean:.2f} s, largest {top:.2f} s; "
              f"with the burst {slow:.1f} s, largest {worst:.1f} s")
        assert slow > 20 * mean
    end = max(r.first for r in burst if r.unit == NOISY and r.arrived < (START + SPREAD) * 1_000) / 1_000
    print(f"the last log got its first token {end - START:.0f} s after the burst began")
    written = LOGS * sum(UNITS[NOISY])
    print(f"the burst wrote {written:,} tokens to the cache, the cache of the fleet holds {CARDS * CACHE:,}, "
          f"{written / (CARDS * CACHE):.1f} times fewer")
