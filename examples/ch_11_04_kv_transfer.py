"""Перенос KV-кэша с карты prefill на карту decode: объём, время, передача по слоям."""
STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, модель шага из главы 6
LAYERS = 36                           # Qwen3 8B, глава 2
LAYER_BYTES = 4_096                   # KV-кэш одного токена в одном слое: 147 456 / 36
TOKEN_BYTES = LAYERS * LAYER_BYTES
LINKS = (10, 25, 100, 400)            # Гбит/с

# Сколько токенов передать: запрос без начала, которое уже есть на карте decode.
LOAD = {"массовый рынок": 150, "корпоративные клиенты": 400, "домашний интернет": 250, "оптовые услуги": 800,
        "эксплуатация сети": 4_200}


def milliseconds(size: float, link: float) -> float:
    return size * 8 / (link * 1e9) * 1_000


def whole(tokens: int, link: float) -> float:
    """Задержка после prefill, если кэш уходит только целиком."""
    return milliseconds(tokens * TOKEN_BYTES, link)


def by_layers(tokens: int, link: float) -> float:
    """Задержка после prefill, если каждый слой уходит сразу после вычисления."""
    step = STEP + PER_SEQUENCE + PER_TOKEN * tokens
    sent = 0.0
    for layer in range(1, LAYERS + 1):
        ready = step * layer / LAYERS
        sent = max(sent, ready) + milliseconds(tokens * LAYER_BYTES, link)
    return sent - step


if __name__ == "__main__":
    assert TOKEN_BYTES == 147_456
    speed = 1_000 / PER_TOKEN
    print(f"prefill карты: {speed:,.0f} токенов/с, создаётся кэша: {speed * TOKEN_BYTES / 1e9:.1f} ГБ/с "
          f"или {speed * TOKEN_BYTES * 8 / 1e9:.1f} Гбит/с")
    for unit, tokens in LOAD.items():
        print(f"{unit}: {tokens:,} токенов, {tokens * TOKEN_BYTES / 1e6:.0f} МБ, "
              f"prefill {tokens * PER_TOKEN:.0f} мс, "
              + ", ".join(f"{link} Гбит/с {whole(tokens, link):.1f} мс" for link in LINKS))
    tokens = LOAD["эксплуатация сети"]
    for link in LINKS:
        late, early = whole(tokens, link), by_layers(tokens, link)
        print(f"{tokens:,} токенов, {link} Гбит/с: целиком {late:.1f} мс, по слоям {early:.1f} мс")
    mean = sum(LOAD.values()) / len(LOAD)
    volume = mean * TOKEN_BYTES
    print(f"средний запрос: {mean:,.0f} токенов, {volume / 1e6:.0f} МБ")
    for rate in (6.0, 1_000 / (STEP + PER_SEQUENCE + PER_TOKEN * mean)):
        print(f"{rate:.1f} запроса/с: {rate * volume * 8 / 1e9:.1f} Гбит/с")
    assert by_layers(tokens, 100) < whole(tokens, 100) / 10 and by_layers(tokens, 10) > whole(tokens, 10) / 3
