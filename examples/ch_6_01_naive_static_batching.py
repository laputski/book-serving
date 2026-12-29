"""Статический батч: состав не меняется, пока не закончен самый длинный ответ."""
from dataclasses import dataclass

# Миллисекунды. Границы главы 1 для Qwen3 8B в FP8 на NVIDIA L4: чтение весов,
# чтение кэша одной последовательности на 3 350 токенов, prefill одного токена.
STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613


def step_time(sequences: int, prefill: int = 0) -> float:
    return STEP + PER_SEQUENCE * sequences + PER_TOKEN * prefill


@dataclass(frozen=True)
class Request:
    name: str
    arrival: float                    # мс от начала расчёта
    prompt: int                       # токены запроса
    answer: int                       # токены ответа, серверу заранее не известны


# Допущение о нагрузке Orion: токены запроса и ответа пяти подразделений.
PROFILE = [(600, 80), (1_500, 250), (900, 120), (2_500, 400), (6_000, 300)]
EIGHT = [Request(name, arrival * 1_000.0, *PROFILE[unit])
         for name, arrival, unit in zip("ABCDEFGH", (0, 0, 0, 0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 0, 2, 1),
                                        strict=True)]
QUEUE = [Request(str(i), 0.0, *PROFILE[i % 5]) for i in range(200)]
LAPTOP = [Request(str(i), 0.0, 256, (32, 64, 128, 256)[i % 4]) for i in range(64)]     # нагрузка упражнения


@dataclass
class Result:
    finish: dict[str, float]          # когда ответ отдан клиенту
    idle: float                       # доля мест, в которых шаг не дал нужного токена
    padding: float                    # доля дополнения среди токенов prefill


def serve(requests: list[Request], places: int) -> Result:
    waiting, now = list(requests), 0.0
    finish: dict[str, float] = {}
    slots = useful = padded = 0
    while waiting:
        now = max(now, waiting[0].arrival)
        batch = [r for r in waiting if r.arrival <= now][:places]
        waiting = [r for r in waiting if r not in batch]
        longest_prompt = max(r.prompt for r in batch)
        steps = max(r.answer for r in batch)
        now += step_time(places, places * longest_prompt)      # короткие запросы дополнены
        now += (steps - 1) * step_time(places)
        finish |= {r.name: now for r in batch}
        slots += places * steps
        useful += sum(r.answer for r in batch)
        padded += places * longest_prompt
    return Result(finish, 1 - useful / slots, 1 - sum(r.prompt for r in requests) / padded)


if __name__ == "__main__":
    print(f"шаг: чтение весов {STEP} мс, последовательность {PER_SEQUENCE} мс, "
          f"prefill 1 000 токенов {1_000 * PER_TOKEN:.1f} мс")
    small = serve(EIGHT, places=4)
    for r in EIGHT:
        print(f"  {r.name}: пришёл {r.arrival / 1_000:.0f} с, запрос {r.prompt:,}, ответ {r.answer}, "
              f"отдан в {small.finish[r.name] / 1_000:.1f} с")
    for title, requests, places in (("8 запросов, 4 места", EIGHT, 4),
                                    ("200 запросов, 8 мест", QUEUE, 8),
                                    ("упражнение: 64 запроса, 4 места", LAPTOP, 4)):
        result = serve(requests, places)
        total = max(result.finish.values())
        mean = sum(result.finish[r.name] - r.arrival for r in requests) / len(requests)
        print(f"{title}: всего {total / 1_000:.1f} с, {sum(r.answer for r in requests) / total * 1_000:.0f} токенов/с, "
              f"полная задержка в среднем {mean / 1_000:.1f} с")
        print(f"  мест впустую {result.idle:.0%}, занято {places * (1 - result.idle):.1f} из {places}, "
              f"дополнение в prefill {result.padding:.0%}")
    assert small.finish["A"] == small.finish["D"]            # 80 токенов ждали 400
