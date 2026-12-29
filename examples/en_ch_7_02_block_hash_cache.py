"""Prefix cache on blocks: a chain of hashes, reference counts, eviction of the least recently used."""
import hashlib
import random
from collections import OrderedDict, deque
from dataclasses import dataclass

BLOCK = 64                            # tokens, the default block size of vLLM 0.36.0
CAPACITY = 1_341                      # cache blocks on an L4, chapter 6
PER_TOKEN = 0.0613                    # ms per prefill token, chapter 6
type Tokens = list[str]


@dataclass
class Block:
    digest: bytes | None = None       # None: the block is not full and cannot be looked up
    refs: int = 0


class BlockCache:
    def __init__(self, capacity: int = CAPACITY) -> None:
        self.blocks = [Block() for _ in range(capacity)]
        self.by_hash: dict[bytes, int] = {}
        self.free = OrderedDict.fromkeys(range(capacity))      # the head of the queue is evicted first

    @staticmethod
    def chain(tokens: Tokens, salt: str) -> list[bytes]:
        """The hash of a block includes the hash of the block before it, so it covers the whole prefix."""
        parent, hashes = b"", []
        for start in range(0, len(tokens) - BLOCK + 1, BLOCK):
            extra = salt if start == 0 else ""
            parent = hashlib.sha256(repr((parent, tokens[start:start + BLOCK], extra)).encode()).digest()
            hashes.append(parent)
        return hashes

    def allocate(self, prompt: Tokens, answer: int, salt: str = "") -> tuple[list[int], int] | None:
        """The blocks of a sequence and the number of prompt tokens taken from the cache."""
        tokens = prompt + [f"{prompt[-1]}, answer/{i}" for i in range(answer)]
        hashes = self.chain(tokens, salt)
        hit: list[int] = []
        for digest in hashes[:(len(prompt) - 1) // BLOCK]:     # the last token is always computed
            if digest not in self.by_hash:
                break
            hit.append(self.by_hash[digest])
        new = -(-len(tokens) // BLOCK) - len(hit)
        if new > len(self.free) - sum(self.blocks[i].refs == 0 for i in hit):
            return None
        for i in hit:
            self.blocks[i].refs += 1
            self.free.pop(i, None)                             # in use again, must not be evicted
        held = list(hit)
        for key in [*hashes, None][len(hit):][:new]:
            i, _ = self.free.popitem(last=False)
            if (old := self.blocks[i].digest) is not None and self.by_hash.get(old) == i:
                del self.by_hash[old]                          # eviction
            self.blocks[i] = Block(key, refs=1)
            if key is not None:
                self.by_hash.setdefault(key, i)
            held.append(i)
        return held, len(hit) * BLOCK

    def release(self, held: list[int]) -> None:
        for i in reversed(held):                               # the tail of a prefix is queued before its head
            self.blocks[i].refs -= 1
            if self.blocks[i].refs == 0:
                self.free[i] = None
                if self.blocks[i].digest is None:
                    self.free.move_to_end(i, last=False)       # nothing to look up, reuse it first


@dataclass
class Request:
    prompt: Tokens
    answer: int
    salt: str = ""


def hit_rate(requests: list[Request], capacity: int = CAPACITY, replicas: int = 1, running: int = 8) -> float:
    """Share of prompt tokens taken from the cache; each replica holds `running` sequences."""
    rng = random.Random(7)
    copies = [(BlockCache(capacity), deque[list[int]]()) for _ in range(replicas)]
    cached = 0
    for r in requests:
        cache, active = rng.choice(copies)
        if len(active) == running:
            cache.release(active.popleft())
        while (got := cache.allocate(r.prompt, r.answer, r.salt)) is None:
            cache.release(active.popleft())
        active.append(got[0])
        cached += got[1]
    return cached / sum(len(r.prompt) for r in requests)


def piece(name: str, length: int) -> Tokens:
    return [f"{name}/{i}" for i in range(length)]


# Assumed load of Orion, as in naive_prefix: the whole prompt, its shared beginning, the answer.
COMPANY = 320
PROFILE = {"consumer": (600, 450, 80), "enterprise": (1_500, 1_100, 250),
           "home internet": (900, 650, 120), "wholesale": (2_500, 1_700, 400),
           "network operations": (6_000, 1_800, 300)}


def questions(count: int = 400, first: str = "", shuffle: bool = False, salt: str = "") -> list[Request]:
    """Single questions: company rules, instructions, four tools, a part of their own."""
    rng, result = random.Random(1), []
    for n in range(count):
        unit = list(PROFILE)[n % 5]
        total, shared, answer = PROFILE[unit]
        user = f"{unit}, employee {rng.randrange(20)}"
        opening = {"": [], "time": piece(f"time {n}", 16), "name": piece(user, 16)}[first]
        tool = (shared - COMPANY) // 8                         # tools take half of the instructions
        order = rng.sample(range(4), 4) if shuffle else range(4)
        tools = [token for k in order for token in piece(f"{unit}, tool {k}", tool)]
        prompt = (opening + piece("company", COMPANY) + piece(unit, shared - COMPANY - 4 * tool) + tools
                  + piece(f"question {n}", total - shared))
        result.append(Request(prompt, answer, {"": "", "unit": unit, "employee": user}[salt]))
    return result


def dialogues(count: int, turns: int = 10, limit: int = 10**6, keep: float = 1.0) -> list[Request]:
    """Enterprise dialogues in turn; when the limit is exceeded, the oldest questions and answers are dropped."""
    total, shared, answer = PROFILE["enterprise"]
    history: list[list[Tokens]] = [[] for _ in range(count)]
    result = []
    for turn in range(turns):
        for d, past in enumerate(history):
            question = piece(f"dialogue {d}, question {turn}", total - shared)
            size = shared + sum(map(len, past)) + len(question)
            if size > limit:
                while past and shared + sum(map(len, past)) + len(question) > keep * limit:
                    past.pop(0)
            prompt = piece("instructions", shared) + [t for p in past for t in p] + question
            result.append(Request(prompt, answer))
            past.append(question + [f"{question[-1]}, answer/{i}" for i in range(answer)])
    return result


def report(title: str, load: list[Request], capacity: int = CAPACITY, replicas: int = 1) -> float:
    rate = hit_rate(load, capacity, replicas)
    prefill = sum(len(r.prompt) for r in load) * (1 - rate) / len(load)
    print(f"{title}: hits {rate:.1%}, prefill per prompt {prefill:,.0f} tokens, {prefill * PER_TOKEN:.0f} ms")
    return rate


if __name__ == "__main__":
    print(f"one block: {BLOCK * PER_TOKEN:.1f} ms of prefill, company rules: {COMPANY // BLOCK} blocks")
    base = report("single questions", questions())
    clock = report("  time of the request on the first line", questions(first="time"))
    report("  name of the employee on the first line", questions(first="name"))
    report("  tools in random order", questions(shuffle=True))
    report("  a salt per business unit", questions(salt="unit"))
    report("  a salt per employee", questions(salt="employee"))
    report("  four replicas, random choice", questions(), replicas=4)
    for count in (8, 16, 32, 64):
        load = dialogues(count)
        need = len({digest for r in load for digest in BlockCache.chain(r.prompt, "")})
        print(f"dialogues {count}, blocks needed {need:,}, available {CAPACITY:,}")
        small = report("  memory of the L4", load)
        large = report("  ten times the memory", load, 10 * CAPACITY)
    report("8 dialogues, four replicas, random choice", dialogues(8), replicas=4)
    for title, limit, keep in (("no limit", 10**6, 1.0), ("limit 4,096, one question at a time", 4_096, 1.0),
                               ("limit 4,096, down to half at once", 4_096, 0.5)):
        report(f"8 dialogues of 20 questions, {title}", dialogues(8, 20, limit, keep), 10 * CAPACITY)
    assert clock == 0 and base > 0.48 and small < large / 3
