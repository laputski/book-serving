"""LoRA-адаптеры на одной карте: сколько памяти занимает слот и как часто запрос ждёт адаптер."""
import heapq
import random
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass

HIDDEN, HEADS, KV_HEADS, HEAD, INNER, LAYERS = 4_096, 32, 8, 128, 12_288, 36     # config.json Qwen3 8B
# Линейные слои блока: вход и выход матрицы.
MATRICES = {"q_proj": (HIDDEN, HEADS * HEAD), "k_proj": (HIDDEN, KV_HEADS * HEAD),
            "v_proj": (HIDDEN, KV_HEADS * HEAD), "o_proj": (HEADS * HEAD, HIDDEN),
            "gate_proj": (HIDDEN, INNER), "up_proj": (HIDDEN, INNER), "down_proj": (INNER, HIDDEN)}
BF16, FP8 = 2, 1                                              # байт на число
KV_TOKEN, KV_TOKENS = 147_456, 1_341 * 64                     # байт на токен и токенов в кэше карты
DISK, PCIE = 6.8e9, 32e9                                      # байт/с, глава 7
# Допущения: ответы единиц в токенах, поток единицы на одну карту из восьми, время шага.
ANSWERS = {"массовый рынок": 80, "корпоративные клиенты": 250, "домашний интернет": 120,
           "оптовые услуги": 400, "эксплуатация сети": 300}
RATE, LENGTH, STEP = 1.0 / 8, 20_000, 0.038                   # запросов/с, с, с


def adapter_bytes(rank: int) -> int:
    """Матрица A (вход x ранг) и матрица B (ранг x выход) для каждого линейного слоя."""
    return sum((a + b) * rank for a, b in MATRICES.values()) * LAYERS * BF16


@dataclass(eq=False)
class Request:
    unit: str
    arrived: float
    loaded: bool = False              # адаптер пришлось копировать в слот


class Slots:
    """Слоты на GPU: LRU, но слот занятого адаптера освободить нельзя."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.ready: OrderedDict[str, None] = OrderedDict()    # от давнего к недавнему
        self.running: Counter[str] = Counter()

    def take(self, r: Request) -> bool:
        if r.unit not in self.ready:
            if len(self.ready) == self.count:
                victim = next((u for u in self.ready if not self.running[u]), None)
                if victim is None:
                    return False                              # все слоты заняты, запрос ждёт
                del self.ready[victim]
            self.ready[r.unit] = None
            r.loaded = True
        self.ready.move_to_end(r.unit)
        self.running[r.unit] += 1
        return True


def simulate(count: int) -> tuple[float, float, float, float]:
    """Доли запросов, которые копируют адаптер и ждут слота; среднее и наибольшее ожидание, с."""
    rng = random.Random(15)
    events: list[tuple[float, int, bool, Request]] = []
    for unit in ANSWERS:
        now = rng.expovariate(RATE)
        while now < LENGTH:
            events.append((now, len(events), True, Request(unit, now)))
            now += rng.expovariate(RATE)
    heapq.heapify(events)
    total = number = len(events)
    slots, waiting, waits, loads = Slots(count), deque[Request](), [], 0
    while events:
        now, _, arrival, r = heapq.heappop(events)
        if arrival:
            waiting.append(r)
        else:
            slots.running[r.unit] -= 1
        for r in list(waiting):                               # запрос без слота пропускают, следующих проверяют
            if slots.take(r):
                waiting.remove(r)
                waits.append(now - r.arrived)
                loads += r.loaded
                heapq.heappush(events, (now + ANSWERS[r.unit] * STEP, number := number + 1, False, r))
    return loads / total, sum(w > 0 for w in waits) / total, sum(waits) / total, max(waits)


if __name__ == "__main__":
    base = sum(a * b for a, b in MATRICES.values()) * LAYERS * FP8
    print(f"линейные слои Qwen3 8B в FP8: {base / 1e9:.2f} ГБ, KV-кэш карты: {KV_TOKEN * KV_TOKENS / 1e9:.2f} ГБ")
    for rank in (8, 16, 32, 64):
        size = adapter_bytes(rank)
        print(f"ранг {rank}: адаптер {size / 1e6:.1f} МБ, {size / base:.1%} линейных слоёв; "
              f"с диска {size / DISK * 1e3:.1f} мс, из памяти CPU {size / PCIE * 1e3:.1f} мс; "
              f"5 слотов {5 * size / 1e6:,.0f} МБ = {5 * size / KV_TOKEN:,.0f} токенов KV-кэша, "
              f"{5 * size / KV_TOKEN / KV_TOKENS:.1%}")
    print(f"поток на карту {RATE * len(ANSWERS):.3f} запроса/с, шаг {STEP * 1e3:.0f} мс")
    for count in range(1, 6):
        loads, share, mean, top = simulate(count)
        print(f"слотов {count}: копируют адаптер {loads:.1%} запросов, ждут слота {share:.1%}, "
              f"ожидание в среднем {mean:.1f} с, наибольшее {top:.0f} с")
    assert share == 0 and adapter_bytes(64) == 8 * adapter_bytes(8)
