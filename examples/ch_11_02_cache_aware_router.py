"""Восемь реплик и маршрутизатор: оценка сравнивает длину префикса в кэше с нагрузкой реплики."""
import hashlib
import heapq
import random
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, модель шага из главы 6
PLACES, BUDGET, LIMIT = 24, 2_048, 1_024                      # настройки сервера Orion, глава 6
BLOCK, CAPACITY = 64, 1_341                                   # блоков кэша на L4, глава 7
SHARED, QUESTION, ANSWER, TURNS = 1_100, 400, 250, 10         # диалоги корпоративных клиентов, глава 7
REPLICAS, DIALOGUES = 8, 200
RATE, PAUSE = 0.4, 20.0               # допущения: новых диалогов в секунду, пауза между вопросами, с
type Key = tuple[int, int]


def blocks(dialogue: int, tokens: int) -> list[Key]:
    """Полные блоки запроса; блок внутри инструкций одинаков у всех диалогов."""
    return [(-1 if (i + 1) * BLOCK <= SHARED else dialogue, i) for i in range(tokens // BLOCK)]


@dataclass(eq=False)
class Request:
    dialogue: int
    turn: int
    arrived: float
    replica: int = 0
    cached: int = 0
    left: int = 0                     # сколько prefill осталось
    made: int = 0                     # токенов ответа
    first: float = 0.0
    finished: float = 0.0
    held: list[Key] = field(default_factory=list)

    @property
    def prompt(self) -> int:
        return SHARED + (QUESTION + ANSWER) * self.turn + QUESTION


class Replica:
    def __init__(self) -> None:
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.used: Counter[Key] = Counter()                   # блоки выполняемых запросов
        self.idle: OrderedDict[Key, None] = OrderedDict()     # свободные блоки, первым самый старый
        self.busy = False

    def active(self) -> int:
        return len(self.waiting) + len(self.running)

    def cached(self, r: Request) -> int:
        """Самый длинный непрерывный префикс в кэше; последний токен всегда вычисляется."""
        count = 0
        for key in blocks(r.dialogue, r.prompt - 1):
            if key not in self.used and key not in self.idle:
                break
            count += BLOCK
        return count

    def admit(self, r: Request) -> bool:
        keys = blocks(r.dialogue, r.prompt + ANSWER)
        if len(self.used) + sum(key not in self.used for key in keys) > CAPACITY:
            return False
        r.cached, r.held = self.cached(r), keys
        r.left = r.prompt - r.cached
        for key in keys:
            self.idle.pop(key, None)
        self.used.update(keys)
        while len(self.used) + len(self.idle) > CAPACITY:
            self.idle.popitem(last=False)                     # вытеснение
        return True

    def release(self, r: Request) -> None:
        for key in reversed(r.held):
            self.used[key] -= 1
            if not self.used[key]:
                del self.used[key]
                self.idle[key] = None

    def step(self) -> float:
        """Принимает запросы, раздаёт бюджет prefill и возвращает длительность шага."""
        while self.waiting and len(self.running) < PLACES and self.admit(self.waiting[0]):
            self.running.append(self.waiting.popleft())
        left = BUDGET - sum(r.left == 0 for r in self.running)
        prefill = 0
        for r in self.running:
            part = min(r.left, left, LIMIT)
            r.left, left, prefill = r.left - part, left - part, prefill + part
        return STEP + PER_SEQUENCE * len(self.running) + PER_TOKEN * prefill if self.running else 0.0


type Route = Callable[[Request, list[Replica]], int]


def simulate(route: Route) -> list[Request]:
    rng = random.Random(3)
    pauses = random.Random(4)
    pause = [[pauses.expovariate(1 / PAUSE) * 1_000 for _ in range(TURNS)] for _ in range(DIALOGUES)]
    fleet = [Replica() for _ in range(REPLICAS)]
    events: list[tuple[float, int, Request | Replica]] = []
    number, start = 0, 0.0
    for d in range(DIALOGUES):
        start += rng.expovariate(RATE) * 1_000
        events.append((start, number := number + 1, Request(d, 0, start)))
    done: list[Request] = []
    while events:
        now, _, item = heapq.heappop(events)
        if isinstance(item, Request):
            item.replica = route(item, fleet)
            replica = fleet[item.replica]
            replica.waiting.append(item)
            if replica.busy:
                continue
        else:
            replica = item
            for r in [r for r in replica.running if r.left == 0]:
                r.made += 1
                r.first = r.first or now
                if r.made == ANSWER:
                    r.finished = now
                    replica.release(r)
                    replica.running.remove(r)
                    done.append(r)
                    if r.turn + 1 < TURNS:                    # следующий вопрос того же диалога
                        later = now + pause[r.dialogue][r.turn]
                        question = Request(r.dialogue, r.turn + 1, later)
                        heapq.heappush(events, (later, number := number + 1, question))
        duration = replica.step()
        replica.busy = duration > 0
        if replica.busy:
            heapq.heappush(events, (now + duration, number := number + 1, replica))
    return done


def round_robin() -> Route:
    turn = iter(range(10**9))
    return lambda r, fleet: next(turn) % len(fleet)


def least_load(r: Request, fleet: list[Replica]) -> int:
    return min(range(len(fleet)), key=lambda i: fleet[i].active())


def digest(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8])


def session(r: Request, fleet: list[Replica]) -> int:
    return digest(str(r.dialogue)) % len(fleet)


def score(weight: float) -> Route:
    """Доля запроса в кэше минус доля занятых мест с весом; побеждает наибольшая оценка."""
    def route(r: Request, fleet: list[Replica]) -> int:
        return max(range(len(fleet)),
                   key=lambda i: fleet[i].cached(r) / r.prompt - weight * fleet[i].active() / PLACES)
    return route


def own_index(weight: float, capacity: int) -> Route:
    """Та же оценка, но маршрутизатор помнит только свои решения и не знает о вытеснении."""
    sent: list[OrderedDict[Key, None]] = [OrderedDict() for _ in range(REPLICAS)]

    def route(r: Request, fleet: list[Replica]) -> int:
        keys = blocks(r.dialogue, r.prompt - 1)

        def value(i: int) -> float:
            known = next((n for n, key in enumerate(keys) if key not in sent[i]), len(keys)) * BLOCK
            return known / r.prompt - weight * fleet[i].active() / PLACES

        best = max(range(len(fleet)), key=value)
        for key in reversed(keys):
            sent[best][key] = None
            sent[best].move_to_end(key)
        while len(sent[best]) > capacity:
            sent[best].popitem(last=False)
        return best
    return route


def report(title: str, route: Route) -> tuple[float, float]:
    done = simulate(route)
    waits = sorted(r.first - r.arrived for r in done)
    paces = sorted((r.finished - r.first) / (ANSWER - 1) for r in done)
    hits = sum(r.cached for r in done) / sum(r.prompt for r in done)
    top = max(Counter(r.replica for r in done).values()) / len(done)
    tail = int(0.99 * (len(done) - 1))
    mean = sum(waits) / len(waits)
    print(f"{title}: попадания {hits:.1%}, TTFT среднее {mean:,.0f} мс, p99 = {waits[tail]:,.0f} мс, "
          f"TPOT p99 = {paces[tail]:.1f} мс, самая занятая реплика {top:.1%}")
    return hits, mean


if __name__ == "__main__":
    prompt = Request(0, 4, 0.0).prompt                        # пятый вопрос диалога
    for name, held, active in (("A", 57, 20), ("B", 37, 4), ("C", 17, 2)):
        share, load = held * BLOCK / prompt, active / PLACES
        print(f"{prompt:,} токенов, реплика {name}: {held} блоков {share:.2f}, активных {active} {load:.2f}, "
              f"оценка {share - load:.2f}")
    requests = RATE * TURNS
    print(f"допущения: {RATE} нового диалога/с, средняя пауза {PAUSE:.0f} с, диалогов {DIALOGUES} по {TURNS} вопросов")
    print(f"нагрузка: {requests:.0f} запроса/с, на реплику {requests / REPLICAS:.1f} запроса/с "
          f"и {requests * ANSWER / REPLICAS:.0f} токенов/с ответов")
    full = STEP + PER_SEQUENCE * PLACES
    print(f"предел реплики при {PLACES} последовательностях: {PLACES / full * 1_000:.0f} токенов/с")
    blind, slow = report("по кругу", round_robin())
    report("наименьшая нагрузка", least_load)
    report("привязка сеанса", session)
    pure, stuck = report("оценка, вес нагрузки 0", score(0))
    for weight in (0.25, 1, 2, 4):
        good, fast = report(f"оценка, вес нагрузки {weight}", score(weight))
    for capacity in (CAPACITY, 31_250):
        report(f"свой индекс на {capacity:,} блоков, вес нагрузки 1", own_index(1, capacity))
    assert pure < blind < good and fast < slow < stuck
    # Одна реплика из восьми исчезла: сколько диалогов сменят реплику?
    names = [str(d) for d in range(10_000)]
    modulo = sum(digest(n) % 8 != digest(n) % 7 for n in names) / len(names)

    def owner(name: str, replicas: int) -> int:
        return max(range(replicas), key=lambda i: digest(f"{name}/{i}"))

    moved = sum(owner(n, 8) != owner(n, 7) for n in names) / len(names)
    print(f"после потери одной реплики: остаток от деления переносит {modulo:.0%} диалогов, "
          f"согласованное хеширование {moved:.0%}")
