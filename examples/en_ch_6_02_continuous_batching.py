"""Continuous batching: the batch is revised at every step."""
from collections.abc import Callable
from dataclasses import dataclass, field

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # ms, as in naive_static_batching


def step_time(sequences: int, prefill: int = 0) -> float:
    return STEP + PER_SEQUENCE * sequences + PER_TOKEN * prefill


@dataclass
class Request:
    name: str
    arrival: float
    prompt: int
    answer: int
    place: int = -1
    tokens: list[float] = field(default_factory=list)         # when each answer token is ready


PROFILE = [(600, 80), (1_500, 250), (900, 120), (2_500, 400), (6_000, 300)]


def eight() -> list[Request]:
    return [Request(name, arrival * 1_000.0, *PROFILE[unit])
            for name, arrival, unit in zip("ABCDEFGH", (0, 0, 0, 0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 0, 2, 1),
                                           strict=True)]


def queue(count: int, every: float = 0.0) -> list[Request]:
    return [Request(str(i), i * every, *PROFILE[i % 5]) for i in range(count)]


def laptop() -> list[Request]:
    return [Request(str(i), 0.0, 256, (32, 64, 128, 256)[i % 4]) for i in range(64)]     # load of the exercise


def by_arrival(request: Request) -> float:
    return request.arrival


def serve(requests: list[Request], places: int, order: Callable[[Request], float] = by_arrival) -> float:
    """Returns the share of places where a step gave no token."""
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
            request.tokens.append(now)                        # every sequence gets one token
        running = [r for r in running if len(r.tokens) < r.answer]
    return 1 - sum(r.answer for r in requests) / (steps * places)


if __name__ == "__main__":
    small = eight()
    serve(small, places=4)
    for r in small:
        print(f"  {r.name}: place {r.place + 1}, first token at {r.tokens[0] / 1_000:.1f} s, "
              f"returned at {r.tokens[-1] / 1_000:.1f} s")
    for title, requests, places in (("8 requests, 4 places", eight(), 4),
                                    ("200 requests, 8 places", queue(200), 8),
                                    ("exercise: 64 requests, 4 places", laptop(), 4)):
        idle = serve(requests, places)
        total = max(r.tokens[-1] for r in requests)
        mean = sum(r.tokens[-1] - r.arrival for r in requests) / len(requests)
        rate = sum(r.answer for r in requests) / total * 1_000
        print(f"{title}: total {total / 1_000:.1f} s, {rate:.0f} tokens/s, "
              f"mean end-to-end latency {mean / 1_000:.1f} s")
        print(f"  idle places {idle:.0%}, busy {places * (1 - idle):.1f} of {places}")

    # 300 requests, one every 1.1 s: the server is overloaded. A sort key sets the order.
    orders: dict[str, Callable[[Request], float]] = {
        "by arrival": by_arrival,
        "priority for consumer": lambda r: r.arrival + (0 if r.prompt == 600 else 1e9),
        "shortest first": lambda r: r.prompt,
        "shortest with ageing": lambda r: r.prompt + 0.1 * r.arrival,
    }
    worst = {}
    print("300 requests, 8 places, one request every 1.1 s")
    for title, order in orders.items():
        requests = queue(300, every=1_100.0)
        serve(requests, 8, order)
        wait = [(r.tokens[0] - r.arrival) / 1_000 for r in requests]
        worst[title] = max(wait)
        print(f"TTFT, {title}: mean {sum(wait) / 300:.1f} s, consumer {sum(wait[::5]) / 60:.1f} s, "
              f"network operations {sum(wait[4::5]) / 60:.1f} s, worst {max(wait):.1f} s")
    assert max(worst, key=lambda title: worst[title]) == "shortest first"
