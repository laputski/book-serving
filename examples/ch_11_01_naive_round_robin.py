"""Запросы по кругу: чем больше реплик, тем реже диалог находит свой кэш."""
import random
from collections import OrderedDict

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, модель шага из главы 6
BLOCK, CAPACITY = 64, 1_341                                   # блоков кэша на L4, глава 7
LIMIT = 1_024                                                 # prefill одного запроса за шаг
SHARED, QUESTION, ANSWER, TURNS = 1_100, 400, 250, 10         # диалоги корпоративных клиентов, глава 7
LIVE, RUNNING = 14, 5                 # допущение: диалогов и ответов на реплику
type Key = tuple[int, int]


def blocks(dialogue: int, tokens: int) -> list[Key]:
    """Полные блоки запроса; блок внутри инструкций одинаков у всех диалогов."""
    return [(-1 if (i + 1) * BLOCK <= SHARED else dialogue, i) for i in range(tokens // BLOCK)]


class Cache:
    def __init__(self) -> None:
        self.lru: OrderedDict[Key, None] = OrderedDict()

    def serve(self, dialogue: int, prompt: int) -> int:
        """Токены запроса из кэша; после ответа реплика хранит запрос и ответ."""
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
    """Prefill по частям рядом с RUNNING ответами, без очереди."""
    steps = -(-uncached // LIMIT)
    return steps * (STEP + PER_SEQUENCE * (RUNNING + 1)) + PER_TOKEN * uncached


def round_robin(replicas: int, dialogues: int = 100) -> tuple[float, float, float]:
    """Доля попаданий, токены вне кэша и TTFT на запрос; нагрузка на реплику одинакова при любом парке."""
    rng = random.Random(3)
    fleet = [Cache() for _ in range(replicas)]
    names = iter(range(dialogues * replicas))
    turn = {next(names): 0 for _ in range(LIVE * replicas)}   # живые диалоги и номер вопроса
    prompts = hits = requests = 0
    waits = 0.0
    while turn:
        d = rng.choice(list(turn))
        prompt = SHARED + (QUESTION + ANSWER) * turn[d] + QUESTION
        cached = fleet[requests % replicas].serve(d, prompt)  # следующая по кругу реплика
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
    print(f"запрос диалога: первый {SHARED + QUESTION:,} токенов, последний {last:,}, средний {mean:,.0f}")
    print(f"prefill без кэша: в среднем {mean * PER_TOKEN:.0f} мс, последний вопрос {last * PER_TOKEN:.0f} мс")
    rates = []
    for replicas in (1, 2, 4, 8):
        rate, uncached, wait = round_robin(replicas)
        rates.append(rate)
        print(f"реплик {replicas}: попадания {rate:.1%}, вне кэша {uncached:,.0f} токенов, TTFT {wait:.0f} мс")
    assert rates == sorted(rates, reverse=True) and rates[-1] < rates[0] / 2
