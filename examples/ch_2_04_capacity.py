"""Сколько последовательностей помещается в карту узла Helix."""
from dataclasses import dataclass

GIB = 2**30
BLOCK = 64                            # токенов в блоке кэша vLLM 0.36.0, блок выделяется целиком


@dataclass(frozen=True)
class Card:
    memory_gib: float
    share: float                      # доля памяти, доступная серверу
    buffers_gib: float                # графы, активации, контекст драйвера

    def for_cache(self, weights: float) -> float:
        """Байты, которые остаются под кэш."""
        return (self.memory_gib * self.share - self.buffers_gib) * GIB - weights


def sequences(card: Card, weights: float, bytes_per_token: float, tokens: int) -> int:
    blocks = -(-tokens // BLOCK)
    return max(0, int(card.for_cache(weights) // (blocks * BLOCK * bytes_per_token)))


# Байты весов Qwen3 8B. В файле FP8 1,245 млрд параметров сохранены в BF16.
WEIGHTS = {"BF16": 8_190_735_360 * 2.0, "FP8": 1_244_967_936 * 2.0 + 6_945_767_424}

if __name__ == "__main__":
    card = Card(memory_gib=24, share=0.92, buffers_gib=1.5)
    result = {}
    for precision, weights in WEIGHTS.items():
        print(f"{precision}: веса {weights / GIB:.2f} ГиБ, под кэш {card.for_cache(weights) / GIB:.2f} ГиБ")
        for cache_bits in (16, 8):
            per_token = 147_456 * cache_bits / 16
            row = [sequences(card, weights, per_token, tokens) for tokens in (3_500, 8_000, 32_768)]
            result[precision, cache_bits] = row
            print(f"  кэш {cache_bits} бит: " + ", ".join(map(str, row)))
    assert result["FP8", 16][1] > 2 * result["BF16", 16][1]
    longest = sequences(card, WEIGHTS["FP8"], 147_456, 8_192)
    print(f"FP8, кэш 16 бит, по 8 192 токена: {longest}")
    assert sequences(card, 30e9, 147_456, 3_500) == 0     # веса не поместились
