"""Очередь у каждой бизнес-единицы и виртуальные счётчики: следующим идёт тот, кто получил меньше всех."""
import heapq
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, модель шага из главы 6
CARDS, PLACES, BUDGET, LIMIT = 8, 24, 2_048, 1_024            # парк и настройки сервера Orion
CACHE = 1_341 * 64                                            # токенов KV-кэша на карте, глава 7
SHARED = 450 + 1_100 + 650 + 1_700 + 1_800                    # общие начала пяти единиц лежат в кэше
# Цена токена во времени карты, мс: токен ответа несёт и долю постоянной части шага.
INPUT, OUTPUT = PER_TOKEN, STEP / PLACES + PER_SEQUENCE
# Допущение, главы 7 и 11: токены запроса вне кэша и токены ответа.
UNITS = {"массовый рынок": (150, 80), "корпоративные клиенты": (400, 250), "домашний интернет": (250, 120),
         "оптовые услуги": (800, 400), "эксплуатация сети": (4_200, 300)}
NOISY, SECOND = "эксплуатация сети", "оптовые услуги"
RATE, LENGTH = 1.0, 240               # допущения: запросов/с у каждой единицы, длина расчёта, с
START, SPREAD, LOGS = 60, 10, 400     # допущение: на 60-й секунде за 10 с приходят 400 журналов


@dataclass(eq=False)
class Request:
    unit: str
    arrived: float
    left: int = 0                     # сколько prefill осталось
    first: float = 0.0
    finished: float = 0.0

    def __post_init__(self) -> None:
        self.left, self.answer = UNITS[self.unit]
        self.size = self.left + self.answer                   # место в кэше сверх общего начала


class Fifo:
    """Одна очередь в порядке поступления; учёт ведётся только для сравнения."""

    def __init__(self) -> None:
        self.waiting: dict[str, deque[Request]] = {unit: deque() for unit in UNITS}
        self.service = defaultdict[str, float](float)         # полученное время карты, мс

    def push(self, r: Request) -> None:
        self.waiting[r.unit].append(r)

    def choose(self) -> str | None:
        """Единица, чей запрос будет следующим."""
        waiting = [u for u, q in self.waiting.items() if q]
        return min(waiting, key=lambda u: self.waiting[u][0].arrived, default=None)

    def charge(self, unit: str, cost: float) -> None:
        self.service[unit] += cost


class Fair(Fifo):
    """Virtual Token Counter: наименьший счётчик среди тех, у кого есть ожидающие запросы."""

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        super().__init__()
        self.weights = weights or {}
        self.counter = dict.fromkeys(UNITS, 0.0)
        self.last = NOISY                                     # кого обслужили последним

    def push(self, r: Request) -> None:
        if not self.waiting[r.unit]:                          # единица вернулась: простой не даёт запаса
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
        self.joining: list[Request] = []                      # prefill не закончен
        self.answering: Counter[str] = Counter()
        self.steps, self.used, self.busy = 0, SHARED, False
        self.ends: defaultdict[int, list[Request]] = defaultdict(list)    # номер последнего шага

    def step(self, queue: Fifo) -> float:
        """Сначала начатые запросы, затем выбранные очередью, пока есть бюджет, места и кэш."""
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
            queue.charge(unit, INPUT * r.left)                # prefill учитывается сразу при приёме
            self.used += r.size
            self.joining.append(r)
            compute(r)
        for unit, count in self.answering.items():
            queue.charge(unit, OUTPUT * count)                # каждый шаг даёт по токену на ответ
        running = len(self.joining) + self.answering.total()
        return STEP + PER_SEQUENCE * running + PER_TOKEN * prefill if running else 0.0

    def finish_step(self, now: float) -> list[Request]:
        self.steps += 1
        ended = self.ends.pop(self.steps, [])
        for r in ended:
            r.finished, self.used = now, self.used - r.size
            self.answering[r.unit] -= 1
        for r in [r for r in self.joining if r.left == 0]:    # шаг дал первый токен
            r.first = now
            self.joining.remove(r)
            self.answering[r.unit] += 1
            self.ends[self.steps + r.answer - 1].append(r)
        self.answering = +self.answering
        return ended


def load(units: list[str], bursts: dict[str, int]) -> list[Request]:
    """Ровный поток каждой единицы и всплески; поток единицы не зависит от остальных."""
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
            card = min(cards, key=lambda c: c.busy)           # простаивающая карта, если она есть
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
    """Среднее и наибольшее TTFT в секундах и среднее TPOT в мс за первую минуту всплеска."""
    seen = [r for r in done if r.unit == unit and START <= r.arrived / 1_000 < START + 60]
    waits = [(r.first - r.arrived) / 1_000 for r in seen]
    return sum(waits) / len(waits), max(waits), sum((r.finished - r.first) / (r.answer - 1) for r in seen) / len(seen)


def last_log(done: list[Request]) -> float:
    return max(r.first for r in done if r.unit == NOISY and r.arrived < (START + SPREAD) * 1_000) / 1_000 - START


if __name__ == "__main__":
    print(f"цена токена: запрос {INPUT:.4f} мс, ответ {OUTPUT:.2f} мс, отношение {OUTPUT / INPUT:.0f}")
    for unit, (prompt, answer) in UNITS.items():
        print(f"{unit}: запрос стоит {INPUT * prompt + OUTPUT * answer:,.0f} мс времени карты, "
              f"при весах 1 и 2 {prompt + 2 * answer:,}")
    units = list(UNITS)
    quiet = [u for u in units if u != NOISY]
    calm = simulate(Fifo(), load(units, {}))[0]
    fifo = simulate(Fifo(), load(units, {NOISY: LOGS}))[0]
    fair = simulate(Fair(), load(units, {NOISY: LOGS}))[0]
    pools = {k: simulate(Fifo(), load(quiet, {}), CARDS - k)[0] + simulate(Fifo(), load([NOISY], {NOISY: LOGS}), k)[0]
             for k in (2, 3)}
    for title, done in (("без всплеска", calm), ("одна очередь", fifo), ("счётчики", fair),
                        *((f"отдельные {k} карты", done) for k, done in pools.items())):
        print(f"{title}:")
        for unit in units:
            mean, top, pace = quality(done, unit)
            print(f"  {unit}: TTFT {mean:.2f} с, наибольшее {top:.2f} с, TPOT {pace:.0f} мс")
        if done is not calm:
            print(f"  последний журнал получил первый токен через {last_log(done):.0f} с")
    assert all(quality(fair, u)[0] < 1 < 30 < quality(fifo, u)[0] for u in quiet)
    for title, queue in (("одна очередь", Fifo()), ("счётчики", Fair())):
        q = simulate(queue, load(units, {NOISY: LOGS}), until=START + 18)[1]
        print(f"через 18 с, {title}: ждут " + ", ".join(f"{u} {len(w)}" for u, w in q.waiting.items()))
        if isinstance(q, Fair):
            low = min(q.counter.values())
            print(f"  следующей идёт единица {q.choose()}, счётчики сверх наименьшего: "
                  + ", ".join(f"{u} {(c - low) / 1_000:.2f} с" for u, c in q.counter.items()))
    both = load(units, {NOISY: LOGS, SECOND: LOGS})
    for weight in (1.0, 2.0):
        got: dict[int, dict[str, float]] = {}
        gaps = []
        for moment in range(0, 121, 15):                      # полученное время карт к каждому моменту
            again = [Request(r.unit, r.arrived) for r in both]
            got[moment] = dict(simulate(Fair({NOISY: weight}), again, until=START + moment)[1].service)
            one, two = ((got[moment][u] - got[0][u]) / 1_000 for u in (NOISY, SECOND))
            gaps.append(abs(one / weight - two))
            if moment == 90:
                print(f"два всплеска, вес {weight:.0f} : 1, время карт за 90 с: {NOISY} {one:.0f} с, "
                      f"{SECOND} {two:.0f} с, отношение {one / two:.2f}")
        print(f"  наибольшая разница с учётом веса за 120 с: {max(gaps):.0f} с")
