"""A quota in tokens: a bucket per tenant, max_tokens reserved at admission and refunded after the answer."""
import heapq
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # ms, the step model of Chapter 6
PROMPT, CACHED, ANSWER = 6_000, 1_800, 300                    # a network operations request, Chapter 7
LOGS, SPREAD = 400, 10                # assumption: this many logs arrive within 10 s
RATE = 2 * (PROMPT + ANSWER)          # assumption: tokens/s, twice the usual stream of 1 request/s
DEPTH = 30 * RATE                     # assumption: 30 s of quota in store
TIME = ((PROMPT - CACHED) * PER_TOKEN + ANSWER * (STEP + 17 * PER_SEQUENCE)) / 1_000    # s, 17 logs on a card


@dataclass
class Bucket:
    """A token bucket: it fills at a constant rate up to a limit."""
    rate: float = RATE
    depth: float = DEPTH
    level: float = DEPTH
    seen: float = 0.0
    turn: float = 0.0                                         # until when the quota is already promised
    held: dict[int, int] = field(default_factory=dict)

    def refill(self, now: float) -> None:
        self.level = min(self.depth, self.level + (now - self.seen) * self.rate)
        self.seen = now

    def admit(self, key: int, now: float, need: int, queued: bool = True) -> int:
        """0 if the request is admitted; otherwise the number of seconds for the Retry-After header."""
        self.refill(now)
        if need > self.depth:
            raise ValueError("the request exceeds the whole bucket: a retry will not help, this is a 400 error")
        if self.level >= need:
            self.level -= need
            self.held[key] = need
            return 0
        ready = now + (need - self.level) / self.rate
        if queued:                                            # the next refusal gets a later time
            self.turn = max(ready, self.turn + need / self.rate)
            ready = self.turn
        return max(1, math.ceil(ready - now))

    def settle(self, key: int, now: float, used: int) -> None:
        """After the answer the reservation is replaced by the real usage."""
        self.refill(now)
        self.level = min(self.depth, self.level + self.held.pop(key) - used)


@dataclass
class ChargeLater(Bucket):
    """Usage is charged after the answer; admission looks only at what has been charged."""

    def admit(self, key: int, now: float, need: int, queued: bool = True) -> int:
        self.refill(now)
        if self.level > 0:
            self.held[key] = 0
            return 0
        return math.ceil(-self.level / self.rate) + 1


def run(bucket: Bucket, max_tokens: int, queued: bool = True) -> tuple[Counter[int], int, float, int]:
    """A client repeats a refused request after Retry-After; returns admissions by second, refusals, end, peak."""
    events: list[tuple[float, int, int]] = [(SPREAD * i / LOGS, 1, i) for i in range(LOGS)]
    admitted, refused, active, peak, now = Counter[int](), 0, 0, 0, 0.0
    while events:
        now, kind, i = heapq.heappop(events)
        if kind == 0:
            bucket.settle(i, now, PROMPT + ANSWER)
            active -= 1
        elif wait := bucket.admit(i, now, PROMPT + max_tokens, queued):
            refused += 1
            heapq.heappush(events, (now + wait, 1, i))
        else:
            admitted[int(now)] += 1
            active += 1
            peak = max(peak, active)
            heapq.heappush(events, (now + TIME, 0, i))
    return admitted, refused, now, peak


if __name__ == "__main__":
    print(f"quota: {RATE:,} tokens/s, bucket {DEPTH:,} tokens; one answer lasts {TIME:.0f} s")
    cases: list[tuple[str, Callable[[], Bucket], int, bool]] = [
        ("charge after the answer", ChargeLater, 1_000, True), ("reservation, max_tokens 1,000", Bucket, 1_000, True),
        ("reservation, max_tokens 300", Bucket, 300, True), ("reservation, max_tokens 8,000", Bucket, 8_000, True),
        ("reservation, same Retry-After", Bucket, 1_000, False)]
    for title, kind, limit, queued in cases:
        admitted, refused, end, peak = run(kind(), limit, queued)
        first = sum(n for second, n in admitted.items() if second < SPREAD)
        print(f"{title}: in the first {SPREAD} s {first} admitted ({first * (PROMPT + ANSWER):,} tokens), "
              f"{refused:,} refusals, up to {peak} at once, last answer after {end:.0f} s")
        assert sum(admitted.values()) == LOGS
    bucket = Bucket()
    waits = [bucket.admit(i, SPREAD * i / LOGS, PROMPT + 1_000) for i in range(LOGS)]
    refusals = [w for w in waits if w]
    late = ChargeLater()
    run(late, 1_000)
    debt = -late.level
    print(f"charging after the answer leaves a debt of {debt:,.0f} tokens, paid off after {debt / RATE:.0f} s")
    print(f"429 Too Many Requests, Retry-After: first refusal {refusals[0]} s, last {refusals[-1]} s")
    bucket.settle(0, SPREAD, PROMPT + ANSWER)
    print(f"refund of one reservation: {PROMPT + 1_000:,} - {PROMPT + ANSWER:,} = {1_000 - ANSWER} tokens")
