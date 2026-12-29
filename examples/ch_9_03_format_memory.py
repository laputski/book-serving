"""Сколько занимает каждый формат на карте 24 ГиБ: веса, кэш, чтение за шаг, последовательности."""
from dataclasses import dataclass
from math import ceil

GIB = 2**30
ROOM = (24 * 0.92 - 1.5) * GIB                        # глава 2: доля 0,92, буферы 1,5 ГиБ
REQUEST = ceil(3_500 / 64) * 64                       # токены запроса Helix в целых блоках
BANDWIDTH, FP8_RATE, FP16_RATE = 300e9, 242e12, 121e12        # NVIDIA L4
ARRIVING = 48_000 / 11 / (8 * 3_600)                  # запросов в секунду на заводе, глава 4


def bits_with_scale(bits: int, scale_bits: int, group: int) -> float:
    return bits + scale_bits / group


GROUP = 128                                           # веса с общим масштабом в схеме W4A16
INT4 = bits_with_scale(4, 16, GROUP)
FORMATS = {"BF16": 16.0, "FP8": 8.0, "INT8": 8.0, "INT4": INT4,
           "NVFP4": bits_with_scale(4, 8, 16), "MXFP4": bits_with_scale(4, 8, 32)}
BLOCKS = {"Q8_0": (32 * 8 + 16) / 32, "Q4_K": (256 * 4 + 12 * 8 + 2 * 16) / 256,
          "Q6_K": (256 * 6 + 16 * 8 + 16) / 256}
# Файлы GGUF для Qwen3 8B: байты в памяти и байты без таблицы эмбеддингов (глава 1)
GGUF: dict[str, tuple[float, float]] = {
    "Q8_0": (8_709_518_112, 8_042_336_256), "Q4_K_M": (5_027_783_488, 4_671_766_528),
}


@dataclass(frozen=True)
class Model:
    name: str
    converted: int                                    # параметры, переведённые в новый формат
    kept: int                                         # параметры, оставленные в 16 битах
    head: int                                         # выходная матрица, читается на каждом шаге
    cache: int                                        # байты 16-битного кэша на токен
    attention: int                                    # операции на пару токенов
    experts: int = 0                                  # параметры экспертов внутри converted

    def weights(self, bits: float) -> float:
        return self.converted * bits / 8 + self.kept * 2

    def read(self, bits: float, sequences: int = 1) -> float:
        """Байты весов за шаг; последовательность случайно выбирает 8 экспертов из 128."""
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
    print(f"бит на вес: {listed}; группа INT4: {GROUP}")
    rows = {k: (QWEN_8B.weights(b), QWEN_8B.read(b)) for k, b in FORMATS.items()} | GGUF
    for name, (weights, read) in rows.items():
        full, half = (sequences(weights, QWEN_8B.cache, bits) for bits in (16, 8))
        step, step8 = ((read + 3_350 * QWEN_8B.cache / k) / 1e9 for k in (1, 2))
        print(f"{name}: веса {weights / GIB:.2f} ГиБ, остаток {(ROOM - weights) / GIB:.2f} ГиБ, "
              f"последовательностей {full} и {half}, "
              f"чтение за шаг {step:.2f} и {step8:.2f} ГБ")
    for bits in (16, 8):
        print(f"кэш {bits} бит: {REQUEST * QWEN_8B.cache * bits / 16 / GIB:.2f} ГиБ на запрос")

    loads = [(m, label, rate) for m in (QWEN_8B, QWEN_14B, QWEN_30B)
             for label, rate in (("FP8", FP8_RATE), ("INT4", FP16_RATE))]
    for model, label, rate in loads:
        weights = model.weights(FORMATS[label])
        n = sequences(weights, model.cache)
        prefill = model.prefill(3_200, rate)
        line = f"{model.name} {label}: веса {weights / GIB:.1f} ГиБ, последовательностей {n}"
        if n:
            alone, shared = (BANDWIDTH / (model.read(FORMATS[label], k) + k * 3_350 * model.cache) for k in (1, n))
            line += (f", prefill {prefill:.2f} с, {int(2 / prefill)} за 2 с, "
                     f"decode {alone:.0f} и {shared:.0f} токенов/с")
        print(line)
    print(f"Qwen3 30B-A3B: BF16 {QWEN_30B.weights(16) / GIB:.1f} ГиБ, "
          f"кэш {QWEN_30B.cache / 1024:.0f} КиБ на токен, "
          f"после INT4 остаётся {(ROOM - QWEN_30B.weights(INT4)) / GIB:.2f} ГиБ, "
          f"последовательностей с кэшем 8 бит: "
          f"{sequences(QWEN_30B.weights(INT4), QWEN_30B.cache, 8)}")
    seconds = (QWEN_30B.read(INT4, 15) + 15 * 3_350 * QWEN_30B.cache) / BANDWIDTH
    print(f"ответ из 300 токенов при полной загрузке: {300 * seconds:.0f} с, "
          f"запросов в работе: {ARRIVING * 300 * seconds:.1f}")
    print("бит на параметр, весь файл: " + ", ".join(
        f"{k} {size * 8 / (QWEN_8B.converted + QWEN_8B.kept):.2f}" for k, (size, _) in GGUF.items()))
    q4, q8 = (3_350 * QWEN_8B.cache + GGUF[k][1] for k in ("Q4_K_M", "Q8_0"))
    print(f"Q4_K_M и Q8_0: отношение файлов {GGUF['Q8_0'][0] / GGUF['Q4_K_M'][0]:.2f}, "
          f"отношение чтения {q8 / q4:.2f}")
    assert sequences(QWEN_8B.weights(8), QWEN_8B.cache) == 24          # ответ главы 2
    assert sequences(QWEN_30B.weights(8), QWEN_30B.cache) == 0         # FP8 не помещается в карту


if __name__ == "__main__":
    main()
