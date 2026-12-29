"""Перерасчёт затрат: записи usage превращаются в доли, сумма которых равна стоимости парка."""
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN, PLACES = 27.3, 1.65, 0.0613, 24    # модель шага из главы 6
UNCACHED, OUTPUT = PER_TOKEN, STEP / PLACES + PER_SEQUENCE    # мс времени карты на токен, раздел 15.3
CACHED = UNCACHED / 10                # соглашение: повтор почти не занимает карту, но занимает память кэша
FLEET, CARDS, DAY = 100.0, 8, 86_400  # условных единиц за сутки, карт, секунд


@dataclass(frozen=True)
class Unit:
    requests: int                     # допущение: запросов за сутки
    prompt: int                       # токенов запроса, глава 7
    shared: int                       # из них общее начало
    answer: int                       # средняя длина ответа
    reserve: float                    # допущение: доля парка, которую единица заказала заранее


UNITS = {"массовый рынок": Unit(160_000, 600, 450, 80, 0.20),
         "корпоративные клиенты": Unit(50_000, 1_500, 1_100, 250, 0.20),
         "домашний интернет": Unit(80_000, 900, 650, 120, 0.15),
         "оптовые услуги": Unit(25_000, 2_500, 1_700, 400, 0.15),
         "эксплуатация сети": Unit(35_000, 6_000, 1_800, 300, 0.30)}


def journal() -> Iterator[tuple[str, dict[str, int]]]:
    """Шлюз пишет строку на каждый ответ: кто спрашивал и что вернул сервер в поле usage."""
    rng = random.Random(15)
    for name, u in UNITS.items():
        for _ in range(u.requests):
            hit = rng.random() < 0.97                         # допущение: в 3% случаев начало вытеснено
            yield name, {"prompt_tokens": u.prompt, "cached_tokens": u.shared if hit else 0,
                         "completion_tokens": rng.randint(u.answer // 2, u.answer * 3 // 2)}


def rounded(parts: dict[str, float], total: float) -> dict[str, float]:
    """Округление до сотых, при котором сумма сохраняется (метод наибольших остатков)."""
    cents = {k: int(v * 100) for k, v in parts.items()}
    rest = round(total * 100) - sum(cents.values())
    for k in sorted(parts, key=lambda k: parts[k] * 100 - cents[k], reverse=True)[:rest]:
        cents[k] += 1
    return {k: c / 100 for k, c in cents.items()}


if __name__ == "__main__":
    tokens = Counter[str]()
    time, kinds = defaultdict[str, float](float), defaultdict[str, float](float)
    for name, usage in journal():
        cached, output = usage["cached_tokens"], usage["completion_tokens"]
        fresh = usage["prompt_tokens"] - cached
        tokens[name] += usage["prompt_tokens"] + output
        for kind, cost in (("из кэша", cached * CACHED), ("вне кэша", fresh * UNCACHED), ("ответ", output * OUTPUT)):
            time[name] += cost / 1_000                        # секунды времени карты
            kinds[kind] += cost / 1_000
    capacity = CARDS * DAY
    used = sum(time.values())
    price = FLEET / capacity                                  # условных единиц за секунду карты
    print(f"парк: {capacity:,} с времени карт за сутки, расход при полном батче {used:,.0f} с, {used / capacity:.1%}")
    print("расход: " + ", ".join(f"{k} {v / used:.1%}" for k, v in kinds.items()))
    idle = FLEET - used * price
    print(f"расход стоит {used * price:.2f} единицы, простой {idle:.2f}")
    by_tokens = rounded({n: FLEET * t / sum(tokens.values()) for n, t in tokens.items()}, FLEET)
    by_use = rounded({n: FLEET * t / used for n, t in time.items()}, FLEET)
    by_reserve = rounded({n: t * price + idle * UNITS[n].reserve for n, t in time.items()}, FLEET)
    for n in UNITS:
        print(f"{n}: токенов {tokens[n] / 1e6:.1f} млн, карта {time[n]:,.0f} с; поровну за токен {by_tokens[n]:.2f}, "
              f"простой по расходу {by_use[n]:.2f}, простой по резерву {by_reserve[n]:.2f} "
              f"(расход {time[n] * price:.2f} + простой {idle * UNITS[n].reserve:.2f})")
    for title, bill in (("поровну за токен", by_tokens), ("по расходу", by_use), ("по резерву", by_reserve)):
        assert round(sum(bill.values()), 2) == FLEET
        print(f"{title}: сумма {sum(bill.values()):.2f}")
    assert abs(sum(u.reserve for u in UNITS.values()) - 1) < 1e-9
