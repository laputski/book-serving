"""What each format takes on a 24 GiB card: weights, cache, bytes read, sequences."""
from dataclasses import dataclass
from math import ceil

GIB = 2**30
ROOM = (24 * 0.92 - 1.5) * GIB                        # Chapter 2: share 0.92, buffers 1.5 GiB
REQUEST = ceil(3_500 / 64) * 64                       # tokens of one Helix request in whole blocks
BANDWIDTH, FP8_RATE, FP16_RATE = 300e9, 242e12, 121e12        # NVIDIA L4
ARRIVING = 48_000 / 11 / (8 * 3_600)                  # requests per second at one plant, Chapter 4


def bits_with_scale(bits: int, scale_bits: int, group: int) -> float:
    return bits + scale_bits / group


GROUP = 128                                           # weights that share a scale in the W4A16 scheme
INT4 = bits_with_scale(4, 16, GROUP)
FORMATS = {"BF16": 16.0, "FP8": 8.0, "INT8": 8.0, "INT4": INT4,
           "NVFP4": bits_with_scale(4, 8, 16), "MXFP4": bits_with_scale(4, 8, 32)}
BLOCKS = {"Q8_0": (32 * 8 + 16) / 32, "Q4_K": (256 * 4 + 12 * 8 + 2 * 16) / 256,
          "Q6_K": (256 * 6 + 16 * 8 + 16) / 256}
# GGUF files of Qwen3 8B: bytes in memory, and bytes without the embedding table (Chapter 1)
GGUF: dict[str, tuple[float, float]] = {
    "Q8_0": (8_709_518_112, 8_042_336_256), "Q4_K_M": (5_027_783_488, 4_671_766_528),
}


@dataclass(frozen=True)
class Model:
    name: str
    converted: int                                    # parameters stored in the new format
    kept: int                                         # parameters left in 16 bits
    head: int                                         # output matrix, read at every step
    cache: int                                        # bytes of 16-bit cache per token
    attention: int                                    # operations per pair of tokens
    experts: int = 0                                  # parameters of the experts within converted

    def weights(self, bits: float) -> float:
        return self.converted * bits / 8 + self.kept * 2

    def read(self, bits: float, sequences: int = 1) -> float:
        """Weight bytes per step; each sequence picks 8 experts of 128 at random."""
        touched = 1 - (1 - 8 / 128) ** sequences
        return (self.converted - self.experts * (1 - touched)) * bits / 8 + self.head * 2

    def prefill(self, tokens: int, rate: float) -> float:
        active = self.converted - self.experts * (1 - 8 / 128)
        return (2 * active * tokens + 2 * self.head + self.attention * tokens * (tokens + 1) / 2) / rate


QWEN_8B = Model("Qwen3 8B", 6_945_767_424, 1_244_967_936, 4_096 * 151_936, 147_456, 4 * 36 * 32 * 128)
QWEN_14B = Model("Qwen3 14B", 13_212_057_600, 1_556_249_600, 5_120 * 151_936, 163_840, 4 * 40 * 40 * 128)
QWEN_30B = Model("Qwen3 30B-A3B", 29_896_998_912, 635_123_712, 2_048 * 151_936, 98_304, 4 * 48 * 32 * 128,
                 experts=48 * 128 * 3 * 2_048 * 768)


def sequences(weights: float, cache: int, bits: int = 16) -> int:
    return max(0, int((ROOM - weights) // (REQUEST * cache * bits / 16)))


def main() -> None:
    listed = ", ".join(f"{k} {v:g}" for k, v in (FORMATS | BLOCKS).items())
    print(f"bits per weight: {listed}; INT4 group: {GROUP}")
    rows = {k: (QWEN_8B.weights(b), QWEN_8B.read(b)) for k, b in FORMATS.items()} | GGUF
    for name, (weights, read) in rows.items():
        full, half = (sequences(weights, QWEN_8B.cache, bits) for bits in (16, 8))
        step, step8 = ((read + 3_350 * QWEN_8B.cache / k) / 1e9 for k in (1, 2))
        print(f"{name}: weights {weights / GIB:.2f} GiB, left {(ROOM - weights) / GIB:.2f} GiB, "
              f"sequences {full} and {half}, "
              f"read per step {step:.2f} and {step8:.2f} GB")
    for bits in (16, 8):
        print(f"cache {bits} bits: {REQUEST * QWEN_8B.cache * bits / 16 / GIB:.2f} GiB per request")

    loads = [(m, label, rate) for m in (QWEN_8B, QWEN_14B, QWEN_30B)
             for label, rate in (("FP8", FP8_RATE), ("INT4", FP16_RATE))]
    for model, label, rate in loads:
        weights = model.weights(FORMATS[label])
        n = sequences(weights, model.cache)
        prefill = model.prefill(3_200, rate)
        line = f"{model.name} {label}: weights {weights / GIB:.1f} GiB, sequences {n}"
        if n:
            alone, shared = (BANDWIDTH / (model.read(FORMATS[label], k) + k * 3_350 * model.cache) for k in (1, n))
            line += (f", prefill {prefill:.2f} s, {int(2 / prefill)} in 2 s, "
                     f"decode {alone:.0f} and {shared:.0f} tokens/s")
        print(line)
    print(f"Qwen3 30B-A3B: BF16 {QWEN_30B.weights(16) / GIB:.1f} GiB, "
          f"cache {QWEN_30B.cache / 1024:.0f} KiB per token, "
          f"INT4 leaves {(ROOM - QWEN_30B.weights(INT4)) / GIB:.2f} GiB, "
          f"sequences with an 8-bit cache: "
          f"{sequences(QWEN_30B.weights(INT4), QWEN_30B.cache, 8)}")
    seconds = (QWEN_30B.read(INT4, 15) + 15 * 3_350 * QWEN_30B.cache) / BANDWIDTH
    print(f"answer of 300 tokens at full load: {300 * seconds:.0f} s, "
          f"requests in progress: {ARRIVING * 300 * seconds:.1f}")
    print("bits per parameter, whole file: " + ", ".join(
        f"{k} {size * 8 / (QWEN_8B.converted + QWEN_8B.kept):.2f}" for k, (size, _) in GGUF.items()))
    q4, q8 = (3_350 * QWEN_8B.cache + GGUF[k][1] for k in ("Q4_K_M", "Q8_0"))
    print(f"Q4_K_M and Q8_0: file ratio {GGUF['Q8_0'][0] / GGUF['Q4_K_M'][0]:.2f}, "
          f"read ratio {q8 / q4:.2f}")
    assert sequences(QWEN_8B.weights(8), QWEN_8B.cache) == 24          # the answer of Chapter 2
    assert sequences(QWEN_30B.weights(8), QWEN_30B.cache) == 0         # FP8 does not fit the card


if __name__ == "__main__":
    main()
