"""Пределы скорости prefill и decode по двум характеристикам карты."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Card:
    operations: float                 # пиковая скорость вычислений, операций в секунду
    bandwidth: float                  # пиковая пропускная способность памяти, байт в секунду


@dataclass(frozen=True)
class Work:
    """Что ускоритель выполняет за один шаг."""
    operations: float
    bytes: float

    def times(self, card: Card) -> tuple[float, float]:
        """Сколько миллисекунд занимают операции и сколько занимает обмен с памятью."""
        return 1000 * self.operations / card.operations, 1000 * self.bytes / card.bandwidth


# Qwen3 8B: параметры 36 слоёв хранятся в FP8, выходная матрица хранится в BF16.
LAYERS = 6_945_767_424                # параметры, по одному байту
OUTPUT = 4_096 * 151_936              # параметры, по два байта
WEIGHTS = LAYERS + 2 * OUTPUT         # байт, читаемых на каждом шаге
CACHE = 147_456                       # байт KV-кэша на токен
ATTENTION = 4 * 36 * 32 * 128         # операций на токен в кэше: 36 слоёв, 32 головы размером 128


def prefill(prompt: int) -> Work:
    attention = ATTENTION * prompt * (prompt + 1) / 2
    return Work(2 * LAYERS * prompt + 2 * OUTPUT + attention, WEIGHTS + CACHE * prompt)


def decode(sequences: int, cached: int, weights: int = WEIGHTS) -> Work:
    one = 2 * (LAYERS + OUTPUT) + ATTENTION * cached
    return Work(one * sequences, weights + CACHE * cached * sequences)


L4 = Card(operations=242e12, bandwidth=300e9)     # NVIDIA L4, FP8 без разреженности
M3_MAX_BANDWIDTH = 400e9                          # Apple M3 Max с 40 ядрами GPU
LAPTOP_WEIGHTS = {"Q4_K_M": 4_671_766_528, "Q8_0": 8_042_336_256}   # файл без таблицы векторов токенов

if __name__ == "__main__":
    print(f"за шаг читается весов: {WEIGHTS / 2**30:.2f} ГиБ, {WEIGHTS / 1e9:.2f} ГБ")
    compute, memory = prefill(3_200).times(L4)
    print(f"prefill 3 200 токенов: {prefill(3_200).operations / 1e12:.1f} трлн операций, "
          f"вычисления {compute:.0f} мс, память {memory:.0f} мс, предел {3_200 / compute * 1000:.0f} токенов/с")
    print(f"за 2 с: {2000 // compute:.0f} фаз prefill, следующая закончится через {(2000 // compute + 1) * compute / 1000:.1f} с")
    for sequences in (1, 8, 24):
        work = decode(sequences, cached=3_350)
        compute, memory = work.times(L4)
        print(f"decode, последовательностей: {sequences}, {work.bytes / 1e9:.2f} ГБ, вычисления {compute:.2f} мс, память {memory:.1f} мс, "
              f"{1000 / memory:.1f} токенов/с каждой, {1000 * sequences / memory:.0f} токенов/с вместе")
        assert memory > 15 * compute
    print(f"ответ из 300 токенов рядом с 23 другими: {299 * memory / 1000:.0f} с")
    most = decode(1, 3_350).operations / (CACHE * 3_350)      # только кэш, без чтения весов
    print(f"предел для многих последовательностей: {L4.bandwidth / (CACHE * 3_350):.0f} токенов/с, {most:.0f} операций на байт")
    _, memory = decode(1, 3_350, weights=2 * (LAYERS + OUTPUT)).times(L4)
    print(f"веса BF16, 1 последовательность: {memory:.1f} мс, {1000 / memory:.1f} токенов/с")
    for name, weights in LAPTOP_WEIGHTS.items():
        row = [M3_MAX_BANDWIDTH / (weights + CACHE * cached) for cached in (1_024, 8_192, 32_000)]
        print(f"M3 Max, {name}: " + ", ".join(f"{speed:.1f}" for speed in row) + " токенов/с")
    print(f"карта: {L4.operations / L4.bandwidth:.0f} операций на байт")
    steps = {"prefill": prefill(3_200)} | {f"decode, последовательностей: {n}": decode(n, 3_350) for n in (1, 24)}
    for label, work in steps.items():
        intensity = work.operations / work.bytes
        rate = min(L4.operations, L4.bandwidth * intensity)
        print(f"{label}: {intensity:.1f} операций на байт, достижимо {rate / 1e12:.2f} трлн/с, "
              f"{rate / L4.operations:.1%} пиковой скорости")
    even = next(n for n in range(1, 3_200) if prefill(n).times(L4)[0] >= prefill(n).times(L4)[1])
    print(f"prefill ограничен вычислениями начиная с {even} токенов")
    layer = LAYERS / 36
    print(f"один слой: {layer / 1e6:.0f} МБ, {2 * layer / 1e6:.0f} млн операций на токен, "
          f"чтение {1e3 * layer / L4.bandwidth:.2f} мс, вычисления {1e6 * 2 * layer / L4.operations:.1f} мкс")
