"""Кэш по целому запросу: попадание бывает, только если запрос повторён дословно."""
PER_TOKEN = 0.0613                    # мс на токен prefill, как в главе 6
KIB_PER_TOKEN = 144                   # KV-кэш Qwen3 8B, глава 2
COMPANY = 320                         # общие правила компании, токены

# Допущение о нагрузке Orion: весь запрос и его начало, одинаковое у всех
# запросов бизнес-единицы (правила компании, инструкции, описания инструментов).
PROFILE = {"массовый рынок": (600, 450), "корпоративные клиенты": (1_500, 1_100),
           "домашний интернет": (900, 650), "оптовые услуги": (2_500, 1_700),
           "эксплуатация сети": (6_000, 1_800)}


def piece(name: str, length: int) -> tuple[str, ...]:
    """Фрагмент запроса: одинаковое имя означает одинаковые токены."""
    return tuple(f"{name}/{i}" for i in range(length))


def prompt(unit: str, question: str) -> tuple[str, ...]:
    total, shared = PROFILE[unit]
    return piece("компания", COMPANY) + piece(unit, shared - COMPANY) + piece(f"{unit}, {question}", total - shared)


class WholePromptCache:
    def __init__(self) -> None:
        self.entries: dict[tuple[str, ...], str] = {}

    def cached_tokens(self, tokens: tuple[str, ...]) -> int:
        if tokens in self.entries:
            return len(tokens)
        self.entries[tokens] = "KV-кэш всего запроса"
        return 0


if __name__ == "__main__":
    for unit, (total, shared) in PROFILE.items():
        print(f"{unit}: запрос {total:,}, общее начало {shared:,}, своё {total - shared:,}, "
              f"повторяется {shared / total:.0%}, prefill {total * PER_TOKEN:.1f} мс, "
              f"из них повтор {shared * PER_TOKEN:.1f} мс")
    cache = WholePromptCache()
    requests = [prompt(unit, f"вопрос {i}") for i in range(20) for unit in PROFILE]
    hits = sum(cache.cached_tokens(tokens) for tokens in requests)
    tokens = sum(map(len, requests))
    repeated = 20 * sum(shared for _, shared in PROFILE.values())
    distinct = len({token for request in requests for token in request})
    print(f"{len(requests)} запросов, {tokens:,} токенов: попадания {hits / tokens:.0%}, "
          f"общие начала {repeated / tokens:.1%}")
    print(f"prefill {tokens * PER_TOKEN / 1_000:.1f} с, повторная часть {repeated * PER_TOKEN / 1_000:.1f} с, "
          f"на один запрос {repeated * PER_TOKEN / len(requests):.0f} мс из {tokens * PER_TOKEN / len(requests):.0f} мс")
    print(f"записи занимают {tokens * KIB_PER_TOKEN / 2**20:.1f} ГиБ, "
          f"без повторов хватило бы {distinct * KIB_PER_TOKEN / 2**20:.1f} ГиБ")
    print(f"дословный повтор запроса: {cache.cached_tokens(requests[0])} токенов из кэша")
    assert hits == 0 and cache.cached_tokens(requests[0]) == 600
