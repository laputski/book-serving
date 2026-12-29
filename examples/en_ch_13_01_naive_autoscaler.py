import heapq
import math
import random
from collections import deque
from collections.abc import Callable
from itertools import pairwise

STEP, PER_SEQUENCE, PREFILL = 0.0273, 0.00165, 0.0613 * 1.5    # seconds per step, chapter 6
OUTPUT, PLACES, LIMIT = (90, 105, 120, 135, 150), 10, 8.0      # tokens out, places per replica, seconds
LEAST, MOST, TICK, WINDOW = 2, 10, 15, 300                     # replicas, replicas, seconds, seconds
LOW, HIGH = 0.6, 6.6                                           # documents per second
KNOTS = ((0, LOW), (9, LOW), (9.25, HIGH), (13.5, HIGH), (14.75, LOW), (24, LOW))   # hours after noon

Signal = Callable[[float, int, int, float], float]


def rate(second: float) -> float:
    hour = second / 3600
    for (a, low), (b, high) in pairwise(KNOTS):
        if hour <= b:
            return low + (high - low) * (hour - a) / (b - a)
    return LOW


class Replica:
    def __init__(self, born: float, ready: float) -> None:
        self.born, self.ready, self.clock = born, ready, ready
        self.tokens = self.busy = 0.0
        self.running: list[tuple[float, float]] = []
        self.waiting: deque[tuple[float, int]] = deque()
        self.leaving = False

    def requests(self) -> int:
        return len(self.running) + len(self.waiting)

    def advance(self, now: float, finished: list[tuple[float, float]]) -> None:
        while self.clock <= now:
            while self.waiting and len(self.running) < PLACES and self.clock <= now:
                arrival, output = self.waiting.popleft()
                self.clock = max(self.clock, arrival) + PREFILL
                self.busy += PREFILL
                heapq.heappush(self.running, (self.tokens + output, arrival))
            if not self.running:
                self.clock = now
                return
            step = STEP + PER_SEQUENCE * len(self.running)
            left = (self.running[0][0] - self.tokens) * step
            span = max(0.0, min(left, now - self.clock))
            self.tokens, self.busy, self.clock = self.tokens + span / step, self.busy + span, self.clock + span
            if span < left:
                return
            self.tokens, arrival = heapq.heappop(self.running)
            finished.append((arrival, self.clock - arrival))


def simulate(signal: Signal, start: float) -> tuple[list[tuple[float, float]], float, dict[int, list[float]]]:
    rng, hours = random.Random(1), 0.0
    finished: list[tuple[float, float]] = []
    fleet, wishes = [Replica(0, 0) for _ in range(LEAST)], deque[int](maxlen=WINDOW // TICK)
    trace: dict[int, list[float]] = {}
    arrival = rng.expovariate(LOW)
    for now in range(TICK, 86400 + TICK, TICK):
        while arrival < now:
            serving = [r for r in fleet if r.ready <= arrival and not r.leaving]
            for replica in serving:
                replica.advance(arrival, finished)
            min(serving, key=Replica.requests).waiting.append((arrival, rng.choice(OUTPUT)))
            arrival += rng.expovariate(rate(arrival))
        for replica in fleet:
            if replica.ready <= now:
                replica.advance(now, finished)
        hours += sum(now - r.born for r in fleet if r.leaving and not r.requests()) / 3600
        fleet = [r for r in fleet if not r.leaving or r.requests()]
        active = [r for r in fleet if not r.leaving]
        active.sort(key=lambda r: (r.ready <= now, r.requests()))
        running, waiting = sum(len(r.running) for r in active), sum(len(r.waiting) for r in active)
        busy, ready, current = sum(r.busy for r in active) / TICK, sum(r.ready <= now for r in active), len(active)
        trace[now] = [rate(now), running, waiting, busy / ready, ready, current]
        need = signal(now, running, waiting, busy)
        wishes.append(current if abs(need / current - 1) <= 0.1 else math.ceil(need))
        wanted = wishes[-1] if wishes[-1] >= current else min(current, max(wishes))
        wanted = min(MOST, max(LEAST, min(wanted, max(2 * current, current + 4))))
        fleet += [Replica(now, now + start) for _ in range(current, wanted)]
        for replica in active[:max(0, current - wanted)]:
            replica.leaving, replica.clock = True, min(replica.clock, now)
        for replica in fleet:
            replica.busy = 0.0
    return finished, hours + sum(86400 - r.born for r in fleet) / 3600, trace


def late(finished: list[tuple[float, float]], since: float = 0, until: float = 24) -> float:
    times = [taken for arrival, taken in finished if since <= arrival / 3600 < until]
    return sum(taken > LIMIT for taken in times) / len(times)


def by_utilisation(target: float) -> Signal:
    return lambda now, running, waiting, busy: busy / target


if __name__ == "__main__":
    for places in (1, 7, PLACES):
        seconds = sum(OUTPUT) / len(OUTPUT) * (STEP + PER_SEQUENCE * places) + places * PREFILL
        print(f"{places} at once: {seconds:.1f} s per document, {places / seconds:.2f} documents/s")
    assert seconds < LIMIT
    day = sum(rate(second) for second in range(86400))
    print(f"documents a day: {day:,.0f}, replicas at the peak: {HIGH * seconds / places:.1f}")
    print("target: over 8 s in the day, over 8 s from 21 to 22, replica-hours, changes")
    for target in (0.8, 0.9, 0.95):
        finished, hours, trace = simulate(by_utilisation(target), 600)
        counts = [int(point[5]) for point in trace.values()]
        changes = sum(a != b for a, b in pairwise(counts))
        whole, rise = late(finished), late(finished, 9, 10)
        print(f"{target:.0%}: {whole:.1%}, {rise:.1%}, {hours:.0f}, {changes}")
        if target == 0.9:
            shown = trace
    assert changes == 0
    print("target 90%, five minutes to: documents/s, running, most waiting, utilisation, replicas")
    for minute in range(-15, 91, 5):
        end, clock = 9 * 3600 + 60 * minute, 21 * 60 + minute
        span = [shown[t] for t in range(end - 300 + TICK, end + TICK, TICK)]
        running, share = (sum(point[i] for point in span) / len(span) for i in (1, 3))
        waiting = max(point[2] for point in span)
        print(f"{clock // 60}:{clock % 60:02d} {rate(end):3.1f} {running:2.0f} {waiting:2.0f} "
              f"{share:4.0%} {shown[end][4]:2.0f}")
        assert share > 0.98 or minute < 10
