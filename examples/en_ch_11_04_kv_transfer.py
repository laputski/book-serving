"""Moving the KV cache from a prefill card to a decode card: volume, time, transfer by layers."""
STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # ms, the step model of chapter 6
LAYERS = 36                           # Qwen3 8B, chapter 2
LAYER_BYTES = 4_096                   # KV cache of one token in one layer: 147,456 / 36
TOKEN_BYTES = LAYERS * LAYER_BYTES
LINKS = (10, 25, 100, 400)            # Gbit/s

# Tokens to move: the prompt without the beginning that the decode card already holds.
LOAD = {"consumer": 150, "enterprise": 400, "home internet": 250, "wholesale": 800, "network operations": 4_200}


def milliseconds(size: float, link: float) -> float:
    return size * 8 / (link * 1e9) * 1_000


def whole(tokens: int, link: float) -> float:
    """Delay after the prefill when the cache leaves only as a whole."""
    return milliseconds(tokens * TOKEN_BYTES, link)


def by_layers(tokens: int, link: float) -> float:
    """Delay after the prefill when each layer leaves as soon as it has been computed."""
    step = STEP + PER_SEQUENCE + PER_TOKEN * tokens
    sent = 0.0
    for layer in range(1, LAYERS + 1):
        ready = step * layer / LAYERS
        sent = max(sent, ready) + milliseconds(tokens * LAYER_BYTES, link)
    return sent - step


if __name__ == "__main__":
    assert TOKEN_BYTES == 147_456
    speed = 1_000 / PER_TOKEN
    print(f"prefill of a card: {speed:,.0f} tokens/s, cache produced: {speed * TOKEN_BYTES / 1e9:.1f} GB/s "
          f"or {speed * TOKEN_BYTES * 8 / 1e9:.1f} Gbit/s")
    for unit, tokens in LOAD.items():
        print(f"{unit}: {tokens:,} tokens, {tokens * TOKEN_BYTES / 1e6:.0f} MB, "
              f"prefill {tokens * PER_TOKEN:.0f} ms, "
              + ", ".join(f"{link} Gbit/s {whole(tokens, link):.1f} ms" for link in LINKS))
    tokens = LOAD["network operations"]
    for link in LINKS:
        late, early = whole(tokens, link), by_layers(tokens, link)
        print(f"{tokens:,} tokens, {link} Gbit/s: whole {late:.1f} ms, by layers {early:.1f} ms")
    mean = sum(LOAD.values()) / len(LOAD)
    volume = mean * TOKEN_BYTES
    print(f"mean request: {mean:,.0f} tokens, {volume / 1e6:.0f} MB")
    for rate in (6.0, 1_000 / (STEP + PER_SEQUENCE + PER_TOKEN * mean)):
        print(f"{rate:.1f} requests/s: {rate * volume * 8 / 1e9:.1f} Gbit/s")
    assert by_layers(tokens, 100) < whole(tokens, 100) / 10 and by_layers(tokens, 10) > whole(tokens, 10) / 3
