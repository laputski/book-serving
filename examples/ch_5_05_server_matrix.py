"""Выбор сервера: сначала обязательные требования, затем взвешенные критерии."""

# Свойства подтверждены документацией закреплённых версий.
FEATURES: dict[str, set[str]] = {
    "vLLM": {"веса FP8", "проверка ключа", "схема JSON"},
    "SGLang": {"веса FP8", "веса GGUF", "проверка ключа", "схема JSON"},
    "TensorRT LLM": {"веса FP8", "схема JSON"},
    "llama.cpp": {"веса GGUF", "проверка ключа", "схема JSON", "запуск без Python"},
}
# Оценки от 0 до 3 условные: их ставит команда, которая будет работать с сервером.
SCORES: dict[str, dict[str, int]] = {
    "vLLM": {"опыт": 3, "диагностика": 3, "обновления": 2, "простота": 1},
    "SGLang": {"опыт": 1, "диагностика": 3, "обновления": 1, "простота": 1},
    "TensorRT LLM": {"опыт": 0, "диагностика": 1, "обновления": 3, "простота": 0},
    "llama.cpp": {"опыт": 2, "диагностика": 2, "обновления": 1, "простота": 3},
}
WEIGHTS: dict[str, int] = {"опыт": 3, "диагностика": 3, "обновления": 2, "простота": 1}
SITES: dict[str, set[str]] = {
    "голосовая линия": {"веса FP8", "проверка ключа", "схема JSON"},
    "ключи проверяет шлюз": {"веса FP8", "схема JSON"},
    "рабочая станция клиники": {"веса GGUF", "схема JSON", "запуск без Python"},
}


def total(server: str, weights: dict[str, int]) -> int:
    return sum(weight * SCORES[server][name] for name, weight in weights.items())


def ranking(servers: list[str], weights: dict[str, int]) -> list[str]:
    return sorted(servers, key=lambda server: -total(server, weights))


def choose(required: set[str], weights: dict[str, int]) -> list[str]:
    """Серверы, выполняющие все требования, в порядке убывания оценки."""
    admitted = [server for server in FEATURES if required <= FEATURES[server]]
    return ranking(admitted, weights)


def show(servers: list[str], weights: dict[str, int]) -> str:
    return ", ".join(f"{server} {total(server, weights)}" for server in servers)


if __name__ == "__main__":
    everyone = ranking(list(FEATURES), WEIGHTS)
    print("только оценка:", show(everyone, WEIGHTS))
    for site, required in SITES.items():
        print(f"{site}: {show(choose(required, WEIGHTS), WEIGHTS)}")
        for server in everyone:
            if missing := required - FEATURES[server]:
                print(f"  {server} исключён, нет: {', '.join(sorted(missing))}")

    line, station = SITES["голосовая линия"], SITES["рабочая станция клиники"]
    no_experience = WEIGHTS | {"опыт": 0}
    print("линия без учёта опыта:", show(choose(line, no_experience), no_experience))
    assert everyone[:2] == ["vLLM", "llama.cpp"]          # одна оценка ставит llama.cpp вторым
    assert choose(line, WEIGHTS) == ["vLLM", "SGLang"]
    assert choose(station, WEIGHTS) == ["llama.cpp"]      # лидер по оценке здесь не подходит
    assert len(choose(SITES["ключи проверяет шлюз"], WEIGHTS)) == 3
