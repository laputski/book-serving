"""How many sequences fit a card of the Helix node."""
from dataclasses import dataclass

GIB = 2**30
BLOCK = 64                            # tokens in a cache block of vLLM 0.36.0; a block is allocated whole


@dataclass(frozen=True)
class Card:
    memory_gib: float
    share: float                      # the share of the memory the server may use
    buffers_gib: float                # graphs, activations, the driver context

    def for_cache(self, weights: float) -> float:
        """The bytes left for the cache."""
        return (self.memory_gib * self.share - self.buffers_gib) * GIB - weights


def sequences(card: Card, weights: float, bytes_per_token: float, tokens: int) -> int:
    blocks = -(-tokens // BLOCK)
    return max(0, int(card.for_cache(weights) // (blocks * BLOCK * bytes_per_token)))


# Bytes of the Qwen3 8B weights. The FP8 file keeps 1.245 billion parameters in BF16.
WEIGHTS = {"BF16": 8_190_735_360 * 2.0, "FP8": 1_244_967_936 * 2.0 + 6_945_767_424}

if __name__ == "__main__":
    card = Card(memory_gib=24, share=0.92, buffers_gib=1.5)
    result = {}
    for precision, weights in WEIGHTS.items():
        print(f"{precision}: weights {weights / GIB:.2f} GiB, for the cache {card.for_cache(weights) / GIB:.2f} GiB")
        for cache_bits in (16, 8):
            per_token = 147_456 * cache_bits / 16
            row = [sequences(card, weights, per_token, tokens) for tokens in (3_500, 8_000, 32_768)]
            result[precision, cache_bits] = row
            print(f"  {cache_bits}-bit cache: " + ", ".join(map(str, row)))
    assert result["FP8", 16][1] > 2 * result["BF16", 16][1]
    longest = sequences(card, WEIGHTS["FP8"], 147_456, 8_192)
    print(f"FP8, 16-bit cache, 8,192 tokens each: {longest}")
    assert sequences(card, 30e9, 147_456, 3_500) == 0     # the weights do not fit
