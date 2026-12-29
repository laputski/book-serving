"""Квота в токенах: корзина на арендатора, резерв max_tokens при допуске и возврат после ответа."""
import heapq
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, модель шага из главы 6
PROMPT, CACHED, ANSWER = 6_000, 1_800, 300                    # запрос эксплуатации сети, глава 7
LOGS, SPREAD = 400, 10                # допущение: столько журналов приходит за 10 с
RATE = 2 * (PROMPT + ANSWER)          # допущение: токенов/с, вдвое больше обычного потока в 1 запрос/с
DEPTH = 30 * RATE                     # допущение: запас квоты за 30 с
TIME = ((PROMPT - CACHED) * PER_TOKEN + ANSWER * (STEP + 17 * PER_SEQUENCE)) / 1_000    # с, на карте 17 журналов


@dataclass
class Bucket:
    """Корзина токенов (token bucket): наполняется с постоянной скоростью до предела."""
    rate: float = RATE
    depth: float = DEPTH
    level: float = DEPTH
    seen: float = 0.0
    turn: float = 0.0                                         # до какого момента квота уже обещана
    held: dict[int, int] = field(default_factory=dict)

    def refill(self, now: float) -> None:
        self.level = min(self.depth, self.level + (now - self.seen) * self.rate)
        self.seen = now

    def admit(self, key: int, now: float, need: int, queued: bool = True) -> int:
        """0, если запрос допущен; иначе число секунд для заголовка Retry-After."""
        self.refill(now)
        if need > self.depth:
            raise ValueError("запрос больше всей корзины: повтор не поможет, это ошибка 400")
        if self.level >= need:
            self.level -= need
            self.held[key] = need
            return 0
        ready = now + (need - self.level) / self.rate
        if queued:                                            # следующий отказ получит более поздний срок
            self.turn = max(ready, self.turn + need / self.rate)
            ready = self.turn
        return max(1, math.ceil(ready - now))

    def settle(self, key: int, now: float, used: int) -> None:
        """После ответа резерв заменяется настоящим расходом."""
        self.refill(now)
        self.level = min(self.depth, self.level + self.held.pop(key) - used)


@dataclass
class ChargeLater(Bucket):
    """Расход списывается после ответа; допуск смотрит только на то, что уже списано."""

    def admit(self, key: int, now: float, need: int, queued: bool = True) -> int:
        self.refill(now)
        if self.level > 0:
            self.held[key] = 0
            return 0
        return math.ceil(-self.level / self.rate) + 1


def run(bucket: Bucket, max_tokens: int, queued: bool = True) -> tuple[Counter[int], int, float, int]:
    """Клиент повторяет отклонённый запрос через Retry-After; ответы: допуски по секундам, отказы, конец, пик."""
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
    print(f"квота: {RATE:,} токенов/с, корзина {DEPTH:,} токенов; один ответ длится {TIME:.0f} с")
    cases: list[tuple[str, Callable[[], Bucket], int, bool]] = [
        ("списание после ответа", ChargeLater, 1_000, True), ("резерв, max_tokens 1 000", Bucket, 1_000, True),
        ("резерв, max_tokens 300", Bucket, 300, True), ("резерв, max_tokens 8 000", Bucket, 8_000, True),
        ("резерв, одинаковый Retry-After", Bucket, 1_000, False)]
    for title, kind, limit, queued in cases:
        admitted, refused, end, peak = run(kind(), limit, queued)
        first = sum(n for second, n in admitted.items() if second < SPREAD)
        print(f"{title}: за первые {SPREAD} с допущено {first} ({first * (PROMPT + ANSWER):,} токенов), "
              f"отказов {refused:,}, одновременно до {peak}, последний ответ через {end:.0f} с")
        assert sum(admitted.values()) == LOGS
    bucket = Bucket()
    waits = [bucket.admit(i, SPREAD * i / LOGS, PROMPT + 1_000) for i in range(LOGS)]
    refusals = [w for w in waits if w]
    late = ChargeLater()
    run(late, 1_000)
    debt = -late.level
    print(f"списание после ответа оставляет долг {debt:,.0f} токенов, его погасят через {debt / RATE:.0f} с")
    print(f"429 Too Many Requests, Retry-After: первый отказ {refusals[0]} с, последний {refusals[-1]} с")
    bucket.settle(0, SPREAD, PROMPT + ANSWER)
    print(f"возврат одного резерва: {PROMPT + 1_000:,} - {PROMPT + ANSWER:,} = {1_000 - ANSWER} токенов")
