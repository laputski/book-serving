import heapq
import math
import random
from collections import deque
from collections.abc import Callable
from itertools import pairwise

STEP, PER_SEQUENCE, PREFILL = 0.0273, 0.00165, 0.0613 * 1.5    # секунды на шаг, глава 6
OUTPUT, PLACES, LIMIT = (90, 105, 120, 135, 150), 10, 8.0      # токены ответа, мест на реплику, секунды
LEAST, MOST, TICK, WINDOW = 2, 10, 15, 300                     # реплики, реплики, секунды, секунды
LOW, HIGH = 0.6, 6.6                                           # документы в секунду
KNOTS = ((0, LOW), (9, LOW), (9.25, HIGH), (13.5, HIGH), (14.75, LOW), (24, LOW))   # часы после полудня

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


def by_requests(target: float) -> Signal:
    return lambda now, running, waiting, busy: (running + waiting) / target


def with_schedule(signal: Signal, floor: int) -> Signal:
    def combined(now: float, running: int, waiting: int, busy: float) -> float:
        inside = 8.75 <= now / 3600 < 13.5     # с 20:45 до 1:30
        return max(signal(now, running, waiting, busy), floor if inside else 0)
    return combined


if __name__ == "__main__":
    runs: list[tuple[str, Signal, float]] = [
        ("загрузка 90%", lambda now, running, waiting, busy: busy / 0.9, 600),
        ("только ожидающие", lambda now, running, waiting, busy: waiting, 600),
        ("запросы", by_requests(7), 600),
        ("запросы", by_requests(7), 240),
        ("запросы", by_requests(7), 60),
        ("запросы и расписание", with_schedule(by_requests(7), 6), 600)]
    print("сигнал, запуск: дольше 8 с за сутки, дольше 8 с с 21 до 22, реплико-часы")
    shares = []
    for name, signal, start in runs:
        finished, hours, trace = simulate(signal, start)
        shares.append(late(finished))
        rise = late(finished, 9, 10)
        print(f"{name}, {start:.0f} с: {shares[-1]:.2%}, {rise:.1%}, {hours:.1f}")
    assert shares[5] < 0.0001 < shares[4] * 2 < shares[3] < shares[2] < shares[1]
    peak = [point[5] for now, point in trace.items() if 9.5 <= now / 3600 < 13.5]
    calm = [point[5] for now, point in trace.items() if now / 3600 < 8.5 or now / 3600 > 15.5]
    mean, quiet = sum(peak) / len(peak), sum(calm) / len(calm)
    print(f"с расписанием, реплик: пик {mean:.1f}, наибольшее {max(peak):.0f}, спокойное время {quiet:.1f}")
    times = sorted(taken for _, taken in finished)
    slow, per_hour = times[int(0.95 * len(times))], len(times) / hours
    print(f"95-й процентиль {slow:.1f} с, {len(times):,} документов, {per_hour:,.0f} на реплико-час")
    most = PLACES / (120 * (STEP + PER_SEQUENCE * PLACES) + PLACES * PREFILL)
    print(f"использованная доля наибольшей частоты: {per_hour / 3600 / most:.0%}")
