"""The same eight cards: all do prefill and decode, or some do prefill and the rest decode."""
import heapq
import random
from collections import defaultdict, deque
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # ms, the step model of chapter 6
CARDS, PLACES = 8, 24                 # places for sequences on a card, chapter 6
KV_BYTES = 147_456                    # KV cache of one token, chapter 2
LINK = 100                            # Gbit/s out of a prefill card, assumption
TTFT, SHARE = 1_000.0, 0.99           # assumptions: limit in ms and the share of requests within the limits
type Load = list[tuple[int, int]]     # prompt tokens not found in the cache, answer tokens

# Business units of chapter 7: the shared beginning is cached, the rest of the prompt is computed.
ORION: Load = [(150, 80), (400, 250), (250, 120), (800, 400), (4_200, 300)]
DOCUMENTS: Load = [(6_000, 100)]      # assumption: long documents, nothing cached, short answers


@dataclass(eq=False)
class Request:
    arrived: float
    prompt: int
    answer: int
    left: int                         # prefill still to do
    first: float = 0.0
    finished: float = 0.0


class Card:
    def __init__(self, prefill_only: bool = False) -> None:
        # Without decode on the card there is nobody to protect, so prompts are not split.
        self.prefill_only = prefill_only
        self.budget, self.limit = (8_192, 8_192) if prefill_only else (2_048, 1_024)
        self.waiting: deque[Request] = deque()
        self.joining: list[Request] = []                      # admitted, no token of the answer yet
        self.answering, self.steps = 0, 0
        self.ends: defaultdict[int, list[Request]] = defaultdict(list)    # number of the last step
        self.busy = False
        self.link = 0.0                                       # when the network link becomes free

    def active(self) -> int:
        return len(self.waiting) + len(self.joining) + self.answering

    def step(self) -> float:
        """Admits requests, hands out the prefill budget and returns the duration of the step."""
        while self.waiting and len(self.joining) + self.answering < PLACES:
            self.joining.append(self.waiting.popleft())
        running = len(self.joining) + self.answering
        left, prefill = self.budget - self.answering, 0
        for r in self.joining:
            part = min(r.left, left, self.limit)
            r.left, left, prefill = r.left - part, left - part, prefill + part
        return STEP + PER_SEQUENCE * running + PER_TOKEN * prefill if running else 0.0

    def finish_step(self, now: float) -> tuple[list[Request], list[Request]]:
        """Requests whose prefill has just finished and requests whose answer has just finished."""
        self.steps += 1
        ready = [r for r in self.joining if r.left == 0]
        self.joining = [r for r in self.joining if r.left > 0]
        ended = self.ends.pop(self.steps, [])
        self.answering -= len(ended)
        for r in ended:
            r.finished = now
        if not self.prefill_only:
            self.answering += len(ready)
            for r in ready:                                   # the step has given the first token
                r.first = now
                self.ends[self.steps + r.answer - 1].append(r)
        return ready, ended


def simulate(load: Load, rate: float, prefill: int, link: float, count: int = 2_000) -> list[Request]:
    """prefill: cards of the prefill pool, 0 means that every card does both phases."""
    rng = random.Random(5)
    front = [Card(prefill_only=prefill > 0) for _ in range(prefill or CARDS)]
    back = [Card() for _ in range(CARDS - prefill)]
    events: list[tuple[float, int, Request | Card]] = []
    now, number = 0.0, 0
    for number in range(count):
        now += rng.expovariate(rate) * 1_000
        prompt, answer = rng.choice(load)
        events.append((now, number, Request(now, prompt, answer, prompt)))
    done: list[Request] = []
    while events:
        now, _, item = heapq.heappop(events)
        if isinstance(item, Request):
            card = min(front if item.left else back, key=Card.active)
            card.waiting.append(item)
            if card.busy:
                continue
        else:
            card = item
            ready, ended = card.finish_step(now)
            done += ended
            for r in ready if card.prefill_only else []:      # the cache goes to the decode pool
                card.link = max(card.link, now) + r.prompt * KV_BYTES * 8 / link / 1e6
                heapq.heappush(events, (card.link, number := number + 1, r))
        duration = card.step()
        card.busy = duration > 0
        if card.busy:
            heapq.heappush(events, (now + duration, number := number + 1, card))
    return done


def quality(done: list[Request], tpot: float, ttft: float = TTFT) -> tuple[float, float, float]:
    """Share of requests within both limits, p99 of TTFT and p99 of TPOT."""
    waits = [r.first - r.arrived for r in done]
    paces = [(r.finished - r.first) / (r.answer - 1) for r in done]
    good = sum(w <= ttft and p <= tpot for w, p in zip(waits, paces, strict=True)) / len(done)
    tail = int(0.99 * (len(done) - 1))
    return good, sorted(waits)[tail], sorted(paces)[tail]


def sustainable(load: Load, prefill: int, tpot: float, high: float, link: float = LINK,
                ttft: float = TTFT) -> float:
    """The highest rate at which the required share of requests stays within both limits."""
    low = 0.0
    for _ in range(6):
        middle = (low + high) / 2
        good = quality(simulate(load, middle, prefill, link), tpot, ttft)[0] >= SHARE
        low, high = (middle, high) if good else (low, middle)
    return low


def estimate(prompt: float, answer: float, tpot: float) -> tuple[float, float, int]:
    """Estimate from means, without queues: requests/s together, requests/s apart, prefill cards."""
    n = min(PLACES, (tpot - STEP) / PER_SEQUENCE)             # sequences that fit into the limit
    pace = STEP + PER_SEQUENCE * n
    work = PER_TOKEN * prompt
    # Prefill lengthens the steps, so either fewer sequences fit or, with all places taken, steps grow.
    together = (tpot - STEP) / (tpot * (answer * PER_SEQUENCE + work)) if n < PLACES \
        else PLACES / (answer * pace + PLACES * work)
    apart, best = max((min(k / (work + STEP + PER_SEQUENCE), (CARDS - k) * n / (answer * pace)), k)
                      for k in range(1, CARDS))
    return together * CARDS * 1_000, apart * 1_000, best


PROMPTS, ANSWERS = (125, 250, 500, 1_000, 2_000, 4_000, 8_000), (50, 100, 200, 400, 800)


if __name__ == "__main__":
    alone = STEP + PER_SEQUENCE
    print(f"step with one sequence: {alone:.2f} ms; "
          f"sequences within 50 ms: {(50 - STEP) / PER_SEQUENCE:.1f}, "
          f"within 40 ms: {(40 - STEP) / PER_SEQUENCE:.1f}")
    prompt, answer = sum(p for p, _ in ORION) / len(ORION), sum(a for _, a in ORION) / len(ORION)
    print(f"Orion: {prompt:,.0f} tokens of prefill, {prompt * PER_TOKEN:.0f} ms, {answer:.0f} tokens of answer")
    print(f"assumed: TTFT within {TTFT:,.0f} ms, {SHARE:.0%} of requests within the limits, link {LINK} Gbit/s")
    result = {}
    for title, load, tpot, high, pools in (("Orion", ORION, 50, 12, (0, 1, 2, 3)), ("Orion", ORION, 40, 8, (0, 1, 2)),
                                           ("documents", DOCUMENTS, 50, 10, (0, 4, 5))):
        for k in pools:
            rate = result[title, tpot, k] = sustainable(load, k, tpot, high)
            _, wait, pace = quality(simulate(load, rate, k, LINK), tpot)
            name = f"{k} prefill + {CARDS - k} decode" if k else "8 together"
            print(f"{title}, TPOT {tpot} ms, {name}: {rate:.1f} requests/s, "
                  f"TTFT p99 = {wait:.0f} ms, TPOT p99 = {pace:.1f} ms")
    slow = sustainable(ORION, 2, 50, 12, link=10)
    print(f"Orion, TPOT 50 ms, 2 prefill + 6 decode, link 10 Gbit/s: {slow:.1f} requests/s")
    relaxed = [sustainable(ORION, k, 50, 12, ttft=2_000) for k in (0, 1, 2)]
    print(f"Orion, TPOT 50 ms, TTFT 2,000 ms: 8 together {relaxed[0]:.1f} requests/s, "
          f"1 prefill + 7 decode {relaxed[1]:.1f} requests/s, 2 prefill + 6 decode {relaxed[2]:.1f} requests/s")
    assert result["Orion", 50, 0] > max(result["Orion", 50, k] for k in (1, 2, 3))
    assert result["documents", 50, 5] > 1.3 * result["documents", 50, 0]
    for limit in (50.0, 40.0, 1e9):
        together, apart, k = estimate(prompt, answer, limit)
        title = f"TPOT {limit:.0f} ms" if limit < 1e6 else "no limit on TPOT"
        print(f"estimate for Orion, {title}: together {together:.1f} requests/s, apart {apart:.1f} requests/s, "
              f"prefill cards {k}, difference {apart / together - 1:+.0%}")
    for title, load in (("Orion", ORION), ("documents", DOCUMENTS)):
        p, answers = (sum(column) / len(load) for column in ([p for p, _ in load], [a for _, a in load]))
        shared = 50 / (50 - STEP)                             # card time per ms of useful work at the limit
        work = PER_TOKEN * p
        print(f"{title}, card time of a request: decode {answers * PER_SEQUENCE * shared:.0f} ms, "
              f"prefill together {work * shared:.0f} ms, prefill apart {work + STEP + PER_SEQUENCE:.0f} ms")
    print(f"card time per ms of prefill: {50 / (50 - STEP):.1f} ms at 50 ms, {40 / (40 - STEP):.1f} ms at 40 ms")
    print("gain from separation, TPOT 50 ms, answers of " + ", ".join(map(str, ANSWERS)))
    for p in PROMPTS:
        cells = [estimate(p, a, 50) for a in ANSWERS]
        print(f"prompt {p:,}: " + ", ".join(f"{split / both - 1:+.0%}" for both, split, _ in cells))
    free = max(split / both - 1 for p in PROMPTS for a in ANSWERS for both, split, _ in [estimate(p, a, 1e9)])
    print(f"largest gain without a limit on TPOT: {free:+.0%}")
    assert free < 0
