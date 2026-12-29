"""Непрерывный батчинг: состав батча пересматривается на каждом шаге."""
from collections.abc import Callable
from dataclasses import dataclass, field

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, как в naive_static_batching


def step_time(sequences: int, prefill: int = 0) -> float:
    return STEP + PER_SEQUENCE * sequences + PER_TOKEN * prefill


@dataclass
class Request:
    name: str
    arrival: float
    prompt: int
    answer: int
    place: int = -1
    tokens: list[float] = field(default_factory=list)         # когда готов каждый токен ответа


PROFILE = [(600, 80), (1_500, 250), (900, 120), (2_500, 400), (6_000, 300)]


def eight() -> list[Request]:
    return [Request(name, arrival * 1_000.0, *PROFILE[unit])
            for name, arrival, unit in zip("ABCDEFGH", (0, 0, 0, 0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 0, 2, 1),
                                           strict=True)]


def queue(count: int, every: float = 0.0) -> list[Request]:
    return [Request(str(i), i * every, *PROFILE[i % 5]) for i in range(count)]


def laptop() -> list[Request]:
    return [Request(str(i), 0.0, 256, (32, 64, 128, 256)[i % 4]) for i in range(64)]     # нагрузка упражнения


def by_arrival(request: Request) -> float:
    return request.arrival


def serve(requests: list[Request], places: int, order: Callable[[Request], float] = by_arrival) -> float:
    """Возвращает долю мест, в которых шаг не дал токена."""
    waiting, now, steps = list(requests), 0.0, 0
    running: list[Request] = []
    while waiting or running:
        arrived = sorted((r for r in waiting if r.arrival <= now), key=order)
        admitted = arrived[:places - len(running)]
        if not admitted and not running:
            now = min(r.arrival for r in waiting)
            continue
        free = sorted(set(range(places)) - {r.place for r in running})
        for request, place in zip(admitted, free, strict=False):
            request.place = place
            waiting.remove(request)
        running += admitted
        now += step_time(len(running), sum(r.prompt for r in admitted))
        steps += 1
        for request in running:
            request.tokens.append(now)                        # каждая последовательность получает один токен
        running = [r for r in running if len(r.tokens) < r.answer]
    return 1 - sum(r.answer for r in requests) / (steps * places)


if __name__ == "__main__":
    small = eight()
    serve(small, places=4)
    for r in small:
        print(f"  {r.name}: место {r.place + 1}, первый токен в {r.tokens[0] / 1_000:.1f} с, "
              f"отдан в {r.tokens[-1] / 1_000:.1f} с")
    for title, requests, places in (("8 запросов, 4 места", eight(), 4),
                                    ("200 запросов, 8 мест", queue(200), 8),
                                    ("упражнение: 64 запроса, 4 места", laptop(), 4)):
        idle = serve(requests, places)
        total = max(r.tokens[-1] for r in requests)
        mean = sum(r.tokens[-1] - r.arrival for r in requests) / len(requests)
        rate = sum(r.answer for r in requests) / total * 1_000
        print(f"{title}: всего {total / 1_000:.1f} с, {rate:.0f} токенов/с, "
              f"полная задержка в среднем {mean / 1_000:.1f} с")
        print(f"  мест впустую {idle:.0%}, занято {places * (1 - idle):.1f} из {places}")

    # 300 запросов, по одному раз в 1,1 с: сервер перегружен. Порядок задаёт ключ сортировки.
    orders: dict[str, Callable[[Request], float]] = {
        "по времени поступления": by_arrival,
        "приоритет массового рынка": lambda r: r.arrival + (0 if r.prompt == 600 else 1e9),
        "сначала короткие": lambda r: r.prompt,
        "короткие со старением": lambda r: r.prompt + 0.1 * r.arrival,
    }
    worst = {}
    print("300 запросов, 8 мест, запрос раз в 1.1 с")
    for title, order in orders.items():
        requests = queue(300, every=1_100.0)
        serve(requests, 8, order)
        wait = [(r.tokens[0] - r.arrival) / 1_000 for r in requests]
        worst[title] = max(wait)
        print(f"TTFT, {title}: среднее {sum(wait) / 300:.1f} с, массовый рынок {sum(wait[::5]) / 60:.1f} с, "
              f"эксплуатация сети {sum(wait[4::5]) / 60:.1f} с, наибольшее {max(wait):.1f} с")
    assert max(worst, key=lambda title: worst[title]) == "сначала короткие"
