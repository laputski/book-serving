"""Те же восемь карт: все выполняют обе фазы или одни prefill, а другие decode."""
import heapq
import random
from collections import defaultdict, deque
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, модель шага из главы 6
CARDS, PLACES = 8, 24                 # мест для последовательностей на карте, глава 6
KV_BYTES = 147_456                    # KV-кэш одного токена, глава 2
LINK = 100                            # Гбит/с от карты prefill, допущение
TTFT, SHARE = 1_000.0, 0.99           # допущения: предел в мс и доля запросов в пределах
type Load = list[tuple[int, int]]     # токены запроса вне кэша, токены ответа

# Бизнес-единицы из главы 7: общее начало лежит в кэше, остальное вычисляется.
ORION: Load = [(150, 80), (400, 250), (250, 120), (800, 400), (4_200, 300)]
DOCUMENTS: Load = [(6_000, 100)]      # допущение: длинные документы без кэша, короткие ответы


@dataclass(eq=False)
class Request:
    arrived: float
    prompt: int
    answer: int
    left: int                         # сколько prefill осталось
    first: float = 0.0
    finished: float = 0.0


class Card:
    def __init__(self, prefill_only: bool = False) -> None:
        # Без decode на карте некого защищать, поэтому запросы не делятся на части.
        self.prefill_only = prefill_only
        self.budget, self.limit = (8_192, 8_192) if prefill_only else (2_048, 1_024)
        self.waiting: deque[Request] = deque()
        self.joining: list[Request] = []                      # приняты, но токенов ответа ещё нет
        self.answering, self.steps = 0, 0
        self.ends: defaultdict[int, list[Request]] = defaultdict(list)    # номер последнего шага
        self.busy = False
        self.link = 0.0                                       # когда освободится сеть

    def active(self) -> int:
        return len(self.waiting) + len(self.joining) + self.answering

    def step(self) -> float:
        """Принимает запросы, раздаёт бюджет prefill и возвращает длительность шага."""
        while self.waiting and len(self.joining) + self.answering < PLACES:
            self.joining.append(self.waiting.popleft())
        running = len(self.joining) + self.answering
        left, prefill = self.budget - self.answering, 0
        for r in self.joining:
            part = min(r.left, left, self.limit)
            r.left, left, prefill = r.left - part, left - part, prefill + part
        return STEP + PER_SEQUENCE * running + PER_TOKEN * prefill if running else 0.0

    def finish_step(self, now: float) -> tuple[list[Request], list[Request]]:
        """Запросы, у которых закончился prefill, и запросы, у которых закончился ответ."""
        self.steps += 1
        ready = [r for r in self.joining if r.left == 0]
        self.joining = [r for r in self.joining if r.left > 0]
        ended = self.ends.pop(self.steps, [])
        self.answering -= len(ended)
        for r in ended:
            r.finished = now
        if not self.prefill_only:
            self.answering += len(ready)
            for r in ready:                                   # шаг дал первый токен
                r.first = now
                self.ends[self.steps + r.answer - 1].append(r)
        return ready, ended


def simulate(load: Load, rate: float, prefill: int, link: float, count: int = 2_000) -> list[Request]:
    """prefill: число карт пула prefill, 0 означает, что каждая карта выполняет обе фазы."""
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
            for r in ready if card.prefill_only else []:      # кэш уходит в пул decode
                card.link = max(card.link, now) + r.prompt * KV_BYTES * 8 / link / 1e6
                heapq.heappush(events, (card.link, number := number + 1, r))
        duration = card.step()
        card.busy = duration > 0
        if card.busy:
            heapq.heappush(events, (now + duration, number := number + 1, card))
    return done


def quality(done: list[Request], tpot: float, ttft: float = TTFT) -> tuple[float, float, float]:
    """Доля запросов в обоих пределах, p99 для TTFT и p99 для TPOT."""
    waits = [r.first - r.arrived for r in done]
    paces = [(r.finished - r.first) / (r.answer - 1) for r in done]
    good = sum(w <= ttft and p <= tpot for w, p in zip(waits, paces, strict=True)) / len(done)
    tail = int(0.99 * (len(done) - 1))
    return good, sorted(waits)[tail], sorted(paces)[tail]


def sustainable(load: Load, prefill: int, tpot: float, high: float, link: float = LINK,
                ttft: float = TTFT) -> float:
    """Наибольшая частота, при которой нужная доля запросов укладывается в оба предела."""
    low = 0.0
    for _ in range(6):
        middle = (low + high) / 2
        good = quality(simulate(load, middle, prefill, link), tpot, ttft)[0] >= SHARE
        low, high = (middle, high) if good else (low, middle)
    return low


def estimate(prompt: float, answer: float, tpot: float) -> tuple[float, float, int]:
    """Оценка по средним без очередей: запросов/с вместе, запросов/с раздельно, карт prefill."""
    n = min(PLACES, (tpot - STEP) / PER_SEQUENCE)             # последовательностей в пределах TPOT
    pace = STEP + PER_SEQUENCE * n
    work = PER_TOKEN * prompt
    # Prefill удлиняет шаги: помещается меньше последовательностей или, если места заняты, шаги растут.
    together = (tpot - STEP) / (tpot * (answer * PER_SEQUENCE + work)) if n < PLACES \
        else PLACES / (answer * pace + PLACES * work)
    apart, best = max((min(k / (work + STEP + PER_SEQUENCE), (CARDS - k) * n / (answer * pace)), k)
                      for k in range(1, CARDS))
    return together * CARDS * 1_000, apart * 1_000, best


PROMPTS, ANSWERS = (125, 250, 500, 1_000, 2_000, 4_000, 8_000), (50, 100, 200, 400, 800)


if __name__ == "__main__":
    alone = STEP + PER_SEQUENCE
    print(f"шаг с одной последовательностью: {alone:.2f} мс; "
          f"последовательностей при 50 мс: {(50 - STEP) / PER_SEQUENCE:.1f}, "
          f"при 40 мс: {(40 - STEP) / PER_SEQUENCE:.1f}")
    prompt, answer = sum(p for p, _ in ORION) / len(ORION), sum(a for _, a in ORION) / len(ORION)
    print(f"Orion: {prompt:,.0f} токенов prefill, {prompt * PER_TOKEN:.0f} мс, {answer:.0f} токенов ответа")
    print(f"допущения: TTFT не больше {TTFT:,.0f} мс, {SHARE:.0%} запросов в пределах, канал {LINK} Гбит/с")
    result = {}
    for title, load, tpot, high, pools in (("Orion", ORION, 50, 12, (0, 1, 2, 3)), ("Orion", ORION, 40, 8, (0, 1, 2)),
                                           ("документы", DOCUMENTS, 50, 10, (0, 4, 5))):
        for k in pools:
            rate = result[title, tpot, k] = sustainable(load, k, tpot, high)
            _, wait, pace = quality(simulate(load, rate, k, LINK), tpot)
            name = f"{k} prefill + {CARDS - k} decode" if k else "8 вместе"
            print(f"{title}, TPOT {tpot} мс, {name}: {rate:.1f} запроса/с, "
                  f"TTFT p99 = {wait:.0f} мс, TPOT p99 = {pace:.1f} мс")
    slow = sustainable(ORION, 2, 50, 12, link=10)
    print(f"Orion, TPOT 50 мс, 2 prefill + 6 decode, сеть 10 Гбит/с: {slow:.1f} запроса/с")
    relaxed = [sustainable(ORION, k, 50, 12, ttft=2_000) for k in (0, 1, 2)]
    print(f"Orion, TPOT 50 мс, TTFT 2,000 мс: 8 вместе {relaxed[0]:.1f} запроса/с, "
          f"1 prefill + 7 decode {relaxed[1]:.1f} запроса/с, 2 prefill + 6 decode {relaxed[2]:.1f} запроса/с")
    assert result["Orion", 50, 0] > max(result["Orion", 50, k] for k in (1, 2, 3))
    assert result["документы", 50, 5] > 1.3 * result["документы", 50, 0]
    for limit in (50.0, 40.0, 1e9):
        together, apart, k = estimate(prompt, answer, limit)
        title = f"TPOT {limit:.0f} мс" if limit < 1e6 else "без предела TPOT"
        print(f"оценка для Orion, {title}: вместе {together:.1f} запроса/с, раздельно {apart:.1f} запроса/с, "
              f"карт prefill {k}, разница {apart / together - 1:+.0%}")
    for title, load in (("Orion", ORION), ("документы", DOCUMENTS)):
        p, answers = (sum(column) / len(load) for column in ([p for p, _ in load], [a for _, a in load]))
        shared = 50 / (50 - STEP)                             # время карты на 1 мс полезной работы
        work = PER_TOKEN * p
        print(f"{title}, время карты на запрос: decode {answers * PER_SEQUENCE * shared:.0f} мс, "
              f"prefill вместе {work * shared:.0f} мс, prefill раздельно {work + STEP + PER_SEQUENCE:.0f} мс")
    print(f"время карты на 1 мс prefill: {50 / (50 - STEP):.1f} мс при 50 мс, {40 / (40 - STEP):.1f} мс при 40 мс")
    print("выигрыш от разделения, TPOT 50 мс, длина ответа " + ", ".join(map(str, ANSWERS)))
    for p in PROMPTS:
        cells = [estimate(p, a, 50) for a in ANSWERS]
        print(f"запрос {p:,}: " + ", ".join(f"{split / both - 1:+.0%}" for both, split, _ in cells))
    free = max(split / both - 1 for p in PROMPTS for a in ANSWERS for both, split, _ in [estimate(p, a, 1e9)])
    print(f"наибольший выигрыш без предела TPOT: {free:+.0%}")
    assert free < 0
