"""Одна очередь на весь парк: всплеск одной бизнес-единицы задерживает все остальные."""
import heapq
import random
from collections import defaultdict, deque
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, модель шага из главы 6
CARDS, PLACES, BUDGET, LIMIT = 8, 24, 2_048, 1_024            # парк и настройки сервера Orion
CACHE = 1_341 * 64                                            # токенов KV-кэша на карте, глава 7
SHARED = 450 + 1_100 + 650 + 1_700 + 1_800                    # общие начала пяти единиц лежат в кэше
# Допущение, главы 7 и 11: токены запроса вне кэша и токены ответа.
UNITS = {"массовый рынок": (150, 80), "корпоративные клиенты": (400, 250), "домашний интернет": (250, 120),
         "оптовые услуги": (800, 400), "эксплуатация сети": (4_200, 300)}
NOISY = "эксплуатация сети"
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


class Card:
    def __init__(self) -> None:
        self.joining: list[Request] = []                      # prefill не закончен
        self.answering, self.steps, self.used = 0, 0, SHARED
        self.ends: defaultdict[int, list[Request]] = defaultdict(list)    # номер последнего шага
        self.busy = False

    def step(self, queue: deque[Request]) -> float:
        """Сначала начатые запросы, затем новые из очереди, пока есть бюджет, места и кэш."""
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
            r = queue.popleft()                               # всегда самый старый запрос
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
        for r in ready:                                       # шаг дал первый токен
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
            card = min(cards, key=lambda c: c.busy)           # простаивающая карта, если она есть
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
    """Среднее и наибольшее TTFT в секундах для запросов первой минуты после начала всплеска."""
    waits = [(r.first - r.arrived) / 1_000 for r in done
             if r.unit == unit and START <= r.arrived / 1_000 < START + 60]
    return sum(waits) / len(waits), max(waits)


if __name__ == "__main__":
    print(f"допущения: {RATE:.0f} запрос/с у каждой единицы, на {START}-й секунде {LOGS} журналов за {SPREAD} с")
    calm, burst = simulate(load(0)), simulate(load(LOGS))
    for unit in UNITS:
        (mean, top), (slow, worst) = ttft(calm, unit), ttft(burst, unit)
        print(f"{unit}: TTFT без всплеска {mean:.2f} с, наибольшее {top:.2f} с; "
              f"со всплеском {slow:.1f} с, наибольшее {worst:.1f} с")
        assert slow > 20 * mean
    end = max(r.first for r in burst if r.unit == NOISY and r.arrived < (START + SPREAD) * 1_000) / 1_000
    print(f"последний журнал получил первый токен через {end - START:.0f} с после начала всплеска")
    written = LOGS * sum(UNITS[NOISY])
    print(f"всплеск записал в кэш {written:,} токенов, кэш парка вмещает {CARDS * CACHE:,}, "
          f"в {written / (CARDS * CACHE):.1f} раза меньше")
