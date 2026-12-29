"""LoRA adapters on one card: how much memory a slot takes and how often a request waits for an adapter."""
import heapq
import random
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass

HIDDEN, HEADS, KV_HEADS, HEAD, INNER, LAYERS = 4_096, 32, 8, 128, 12_288, 36     # config.json of Qwen3 8B
# Linear layers of a block: input and output of the matrix.
MATRICES = {"q_proj": (HIDDEN, HEADS * HEAD), "k_proj": (HIDDEN, KV_HEADS * HEAD),
            "v_proj": (HIDDEN, KV_HEADS * HEAD), "o_proj": (HEADS * HEAD, HIDDEN),
            "gate_proj": (HIDDEN, INNER), "up_proj": (HIDDEN, INNER), "down_proj": (INNER, HIDDEN)}
BF16, FP8 = 2, 1                                              # bytes per number
KV_TOKEN, KV_TOKENS = 147_456, 1_341 * 64                     # bytes per token and tokens in the cache of a card
DISK, PCIE = 6.8e9, 32e9                                      # bytes/s, Chapter 7
# Assumptions: answers of the units in tokens, stream of a unit on one card of eight, step time.
ANSWERS = {"consumer": 80, "enterprise": 250, "home internet": 120,
           "wholesale": 400, "network operations": 300}
RATE, LENGTH, STEP = 1.0 / 8, 20_000, 0.038                   # requests/s, s, s


def adapter_bytes(rank: int) -> int:
    """Matrix A (input x rank) and matrix B (rank x output) for each linear layer."""
    return sum((a + b) * rank for a, b in MATRICES.values()) * LAYERS * BF16


@dataclass(eq=False)
class Request:
    unit: str
    arrived: float
    loaded: bool = False              # the adapter had to be copied into a slot


class Slots:
    """Slots on the GPU: LRU, but the slot of an adapter in use cannot be freed."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.ready: OrderedDict[str, None] = OrderedDict()    # from least to most recent
        self.running: Counter[str] = Counter()

    def take(self, r: Request) -> bool:
        if r.unit not in self.ready:
            if len(self.ready) == self.count:
                victim = next((u for u in self.ready if not self.running[u]), None)
                if victim is None:
                    return False                              # every slot is in use, the request waits
                del self.ready[victim]
            self.ready[r.unit] = None
            r.loaded = True
        self.ready.move_to_end(r.unit)
        self.running[r.unit] += 1
        return True


def simulate(count: int) -> tuple[float, float, float, float]:
    """Shares of requests that copy an adapter and that wait for a slot, mean and largest wait, s."""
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
        for r in list(waiting):                               # a request without a slot is skipped, others are tried
            if slots.take(r):
                waiting.remove(r)
                waits.append(now - r.arrived)
                loads += r.loaded
                heapq.heappush(events, (now + ANSWERS[r.unit] * STEP, number := number + 1, False, r))
    return loads / total, sum(w > 0 for w in waits) / total, sum(waits) / total, max(waits)


if __name__ == "__main__":
    base = sum(a * b for a, b in MATRICES.values()) * LAYERS * FP8
    print(f"linear layers in FP8: {base / 1e9:.2f} GB, KV cache per card: {KV_TOKEN * KV_TOKENS / 1e9:.2f} GB")
    for rank in (8, 16, 32, 64):
        size = adapter_bytes(rank)
        print(f"rank {rank}: adapter {size / 1e6:.1f} MB, {size / base:.1%} of the linear layers; "
              f"from disk {size / DISK * 1e3:.1f} ms, from CPU memory {size / PCIE * 1e3:.1f} ms; "
              f"5 slots {5 * size / 1e6:,.0f} MB = {5 * size / KV_TOKEN:,.0f} tokens of KV cache, "
              f"{5 * size / KV_TOKEN / KV_TOKENS:.1%}")
    print(f"stream per card {RATE * len(ANSWERS):.3f} requests/s, step {STEP * 1e3:.0f} ms")
    for count in range(1, 6):
        loads, share, mean, top = simulate(count)
        print(f"slots {count}: {loads:.1%} of requests copy an adapter, {share:.1%} wait for a slot, "
              f"mean wait {mean:.1f} s, largest {top:.0f} s")
    assert share == 0 and adapter_bytes(64) == 8 * adapter_bytes(8)
