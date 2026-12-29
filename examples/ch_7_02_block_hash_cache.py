"""Кэш префиксов на блоках: цепочка хешей, счётчики ссылок, удаление давно не нужных блоков."""
import hashlib
import random
from collections import OrderedDict, deque
from dataclasses import dataclass

BLOCK = 64                            # токены, размер блока vLLM 0.36.0 по умолчанию
CAPACITY = 1_341                      # блоки кэша на L4, глава 6
PER_TOKEN = 0.0613                    # мс на токен prefill, глава 6
type Tokens = list[str]


@dataclass
class Block:
    digest: bytes | None = None       # None: блок неполный, искать его нельзя
    refs: int = 0


class BlockCache:
    def __init__(self, capacity: int = CAPACITY) -> None:
        self.blocks = [Block() for _ in range(capacity)]
        self.by_hash: dict[bytes, int] = {}
        self.free = OrderedDict.fromkeys(range(capacity))      # голова очереди удаляется первой

    @staticmethod
    def chain(tokens: Tokens, salt: str) -> list[bytes]:
        """Хеш блока зависит от хеша предыдущего блока, поэтому описывает весь префикс."""
        parent, hashes = b"", []
        for start in range(0, len(tokens) - BLOCK + 1, BLOCK):
            extra = salt if start == 0 else ""
            parent = hashlib.sha256(repr((parent, tokens[start:start + BLOCK], extra)).encode()).digest()
            hashes.append(parent)
        return hashes

    def allocate(self, prompt: Tokens, answer: int, salt: str = "") -> tuple[list[int], int] | None:
        """Блоки последовательности и число токенов запроса, взятых из кэша."""
        tokens = prompt + [f"{prompt[-1]}, ответ/{i}" for i in range(answer)]
        hashes = self.chain(tokens, salt)
        hit: list[int] = []
        for digest in hashes[:(len(prompt) - 1) // BLOCK]:     # последний токен вычисляется всегда
            if digest not in self.by_hash:
                break
            hit.append(self.by_hash[digest])
        new = -(-len(tokens) // BLOCK) - len(hit)
        if new > len(self.free) - sum(self.blocks[i].refs == 0 for i in hit):
            return None
        for i in hit:
            self.blocks[i].refs += 1
            self.free.pop(i, None)                             # блок снова занят, удалять его нельзя
        held = list(hit)
        for key in [*hashes, None][len(hit):][:new]:
            i, _ = self.free.popitem(last=False)
            if (old := self.blocks[i].digest) is not None and self.by_hash.get(old) == i:
                del self.by_hash[old]                          # удаление блока из кэша
            self.blocks[i] = Block(key, refs=1)
            if key is not None:
                self.by_hash.setdefault(key, i)
            held.append(i)
        return held, len(hit) * BLOCK

    def release(self, held: list[int]) -> None:
        for i in reversed(held):                               # конец префикса станет в очередь раньше начала
            self.blocks[i].refs -= 1
            if self.blocks[i].refs == 0:
                self.free[i] = None
                if self.blocks[i].digest is None:
                    self.free.move_to_end(i, last=False)       # искать нечего, удалить первым


@dataclass
class Request:
    prompt: Tokens
    answer: int
    salt: str = ""


def hit_rate(requests: list[Request], capacity: int = CAPACITY, replicas: int = 1, running: int = 8) -> float:
    """Доля токенов запросов, взятых из кэша; каждая реплика держит `running` последовательностей."""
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


# Допущение о нагрузке Orion, как в naive_prefix: весь запрос, общее начало, ответ.
COMPANY = 320
PROFILE = {"массовый рынок": (600, 450, 80), "корпоративные клиенты": (1_500, 1_100, 250),
           "домашний интернет": (900, 650, 120), "оптовые услуги": (2_500, 1_700, 400),
           "эксплуатация сети": (6_000, 1_800, 300)}


def questions(count: int = 400, first: str = "", shuffle: bool = False, salt: str = "") -> list[Request]:
    """Отдельные вопросы: правила компании, инструкции, четыре инструмента, своя часть."""
    rng, result = random.Random(1), []
    for n in range(count):
        unit = list(PROFILE)[n % 5]
        total, shared, answer = PROFILE[unit]
        user = f"{unit}, сотрудник {rng.randrange(20)}"
        opening = {"": [], "время": piece(f"время {n}", 16), "имя": piece(user, 16)}[first]
        tool = (shared - COMPANY) // 8                         # инструменты занимают половину инструкций
        order = rng.sample(range(4), 4) if shuffle else range(4)
        tools = [token for k in order for token in piece(f"{unit}, инструмент {k}", tool)]
        prompt = (opening + piece("компания", COMPANY) + piece(unit, shared - COMPANY - 4 * tool) + tools
                  + piece(f"вопрос {n}", total - shared))
        result.append(Request(prompt, answer, {"": "", "единица": unit, "сотрудник": user}[salt]))
    return result


def dialogues(count: int, turns: int = 10, limit: int = 10**6, keep: float = 1.0) -> list[Request]:
    """Диалоги корпоративных клиентов по очереди; при превышении предела старые вопросы с ответами отбрасываются."""
    total, shared, answer = PROFILE["корпоративные клиенты"]
    history: list[list[Tokens]] = [[] for _ in range(count)]
    result = []
    for turn in range(turns):
        for d, past in enumerate(history):
            question = piece(f"диалог {d}, вопрос {turn}", total - shared)
            size = shared + sum(map(len, past)) + len(question)
            if size > limit:
                while past and shared + sum(map(len, past)) + len(question) > keep * limit:
                    past.pop(0)
            prompt = piece("инструкции", shared) + [t for p in past for t in p] + question
            result.append(Request(prompt, answer))
            past.append(question + [f"{question[-1]}, ответ/{i}" for i in range(answer)])
    return result


def report(title: str, load: list[Request], capacity: int = CAPACITY, replicas: int = 1) -> float:
    rate = hit_rate(load, capacity, replicas)
    prefill = sum(len(r.prompt) for r in load) * (1 - rate) / len(load)
    print(f"{title}: попадания {rate:.1%}, prefill на запрос {prefill:,.0f} токенов, {prefill * PER_TOKEN:.0f} мс")
    return rate


if __name__ == "__main__":
    print(f"один блок: {BLOCK * PER_TOKEN:.1f} мс prefill, правила компании: {COMPANY // BLOCK} блоков")
    base = report("отдельные вопросы", questions())
    clock = report("  время запроса первой строкой", questions(first="время"))
    report("  имя сотрудника первой строкой", questions(first="имя"))
    report("  инструменты в случайном порядке", questions(shuffle=True))
    report("  соль на бизнес-единицу", questions(salt="единица"))
    report("  соль на сотрудника", questions(salt="сотрудник"))
    report("  четыре реплики, случайный выбор", questions(), replicas=4)
    for count in (8, 16, 32, 64):
        load = dialogues(count)
        need = len({digest for r in load for digest in BlockCache.chain(r.prompt, "")})
        print(f"диалогов {count}, нужно блоков {need:,} из {CAPACITY:,}")
        small = report("  память L4", load)
        large = report("  память в десять раз больше", load, 10 * CAPACITY)
    report("8 диалогов, четыре реплики, случайный выбор", dialogues(8), replicas=4)
    for title, limit, keep in (("без предела", 10**6, 1.0), ("предел 4,096, по одному вопросу", 4_096, 1.0),
                               ("предел 4,096, сразу до половины", 4_096, 0.5)):
        report(f"8 диалогов по 20 вопросов, {title}", dialogues(8, 20, limit, keep), 10 * CAPACITY)
    assert clock == 0 and base > 0.48 and small < large / 3
