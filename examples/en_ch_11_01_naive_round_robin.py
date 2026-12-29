"""Round robin over replicas: the more replicas, the less often a dialogue finds its cache."""
import random
from collections import OrderedDict

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # ms, the step model of chapter 6
BLOCK, CAPACITY = 64, 1_341                                   # cache blocks of an L4, chapter 7
LIMIT = 1_024                                                 # prefill of one request per step
SHARED, QUESTION, ANSWER, TURNS = 1_100, 400, 250, 10         # enterprise dialogues of chapter 7
LIVE, RUNNING = 14, 5                 # assumption: live dialogues and answering sequences per replica
type Key = tuple[int, int]


def blocks(dialogue: int, tokens: int) -> list[Key]:
    """Full blocks of a prompt; a block inside the instructions is the same in all dialogues."""
    return [(-1 if (i + 1) * BLOCK <= SHARED else dialogue, i) for i in range(tokens // BLOCK)]


class Cache:
    def __init__(self) -> None:
        self.lru: OrderedDict[Key, None] = OrderedDict()

    def serve(self, dialogue: int, prompt: int) -> int:
        """Cached tokens of the prompt; afterwards the replica holds the prompt and the answer."""
        cached = 0
        for key in blocks(dialogue, prompt - 1):
            if key not in self.lru:
                break
            cached += BLOCK
        for key in reversed(blocks(dialogue, prompt + ANSWER)):
            self.lru[key] = None
            self.lru.move_to_end(key)
        while len(self.lru) > CAPACITY:
            self.lru.popitem(last=False)
        return cached


def ttft(uncached: int) -> float:
    """Prefill in chunks beside RUNNING answers, without a queue."""
    steps = -(-uncached // LIMIT)
    return steps * (STEP + PER_SEQUENCE * (RUNNING + 1)) + PER_TOKEN * uncached


def round_robin(replicas: int, dialogues: int = 100) -> tuple[float, float, float]:
    """Hit rate, uncached tokens and TTFT per request; the load per replica does not depend on the fleet."""
    rng = random.Random(3)
    fleet = [Cache() for _ in range(replicas)]
    names = iter(range(dialogues * replicas))
    turn = {next(names): 0 for _ in range(LIVE * replicas)}   # live dialogues and their next turn
    prompts = hits = requests = 0
    waits = 0.0
    while turn:
        d = rng.choice(list(turn))
        prompt = SHARED + (QUESTION + ANSWER) * turn[d] + QUESTION
        cached = fleet[requests % replicas].serve(d, prompt)  # the next replica in turn
        requests, prompts, hits = requests + 1, prompts + prompt, hits + cached
        waits += ttft(prompt - cached)
        turn[d] += 1
        if turn[d] == TURNS:
            del turn[d]
            if (new := next(names, None)) is not None:
                turn[new] = 0
    return hits / prompts, (prompts - hits) / requests, waits / requests


if __name__ == "__main__":
    last = SHARED + (QUESTION + ANSWER) * (TURNS - 1) + QUESTION
    mean = SHARED + (QUESTION + ANSWER) * (TURNS - 1) / 2 + QUESTION
    print(f"prompt of a turn: first {SHARED + QUESTION:,} tokens, last {last:,}, mean {mean:,.0f}")
    print(f"prefill without a cache: mean {mean * PER_TOKEN:.0f} ms, last turn {last * PER_TOKEN:.0f} ms")
    rates = []
    for replicas in (1, 2, 4, 8):
        rate, uncached, wait = round_robin(replicas)
        rates.append(rate)
        print(f"replicas {replicas}: hits {rate:.1%}, uncached {uncached:,.0f} tokens, TTFT {wait:.0f} ms")
    assert rates == sorted(rates, reverse=True) and rates[-1] < rates[0] / 2
