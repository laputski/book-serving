"""Веса и кэш DeepSeek V3.2 на одной карте при разных схемах разделения."""
from dataclasses import dataclass

GB, GIB = 1000**3, 1024**3
HIDDEN, LAYERS, DENSE, EXPERTS, HEADS, VOCAB = 7168, 61, 3, 256, 128, 129_280
# Параметры одного слоя. FP8 занимает один байт на параметр, BF16 занимает два.
EXPERT = 3 * HIDDEN * 2048                              # три матрицы одного эксперта
DENSE_MLP = 3 * HIDDEN * 18_432                         # слои 0, 1 и 2 без экспертов
ATTENTION_SPLIT = 1536 * HEADS * 192 + 512 * HEADS * 256 + HEADS * 128 * HIDDEN
ATTENTION_COPIED = HIDDEN * (1536 + 512 + 64) + 1536 * 64 * 128 + HIDDEN * (128 + 64)
ROUTER = 2 * EXPERTS * HIDDEN                           # BF16
TABLE = 2 * VOCAB * HIDDEN                              # эмбеддинги или выходная матрица, BF16

CARD = 141 * GB
ROOM = CARD * 0.92 - 1.5 * GIB                          # доля памяти и буферы из раздела 2.5
CACHE_ROW = 656 + 132                                   # байт на токен и слой: MLA в FP8 и индекс
REQUEST = 6_300                                         # запрос службы эксплуатации сети с ответом


@dataclass(frozen=True)
class Layout:
    tp: int                                             # карт, между которыми разделён слой
    pp: int = 1                                         # ступеней конвейера
    dp: int = 1                                         # копий внимания с общими экспертами

    @property
    def cards(self) -> int:
        return self.tp * self.pp * self.dp

    def stages(self) -> list[range]:
        """Слои ступеней. Остаток от деления vLLM не отдаёт последней ступени."""
        first = -(-LAYERS // self.pp)
        return [range(LAYERS)] if self.pp == 1 else [range(first), range(first, LAYERS)]

    def weights(self, layers: range) -> float:
        """Байт весов на одной карте ступени."""
        if HEADS % self.tp:
            raise ValueError(f"{HEADS} голов не делятся на {self.tp} карт")
        dense = sum(i < DENSE for i in layers)
        moe = len(layers) - dense
        split = len(layers) * ATTENTION_SPLIT + dense * DENSE_MLP + moe * EXPERT
        split += TABLE * ((0 in layers) + (LAYERS - 1 in layers))
        routed = moe * EXPERTS * EXPERT / (self.tp * self.dp)
        return split / self.tp + routed + len(layers) * ATTENTION_COPIED + moe * ROUTER

    def sequences(self) -> int:
        """Сколько запросов помещается в кэш. При MLA каждая карта хранит строку целиком."""
        tokens = -(-REQUEST // 64) * 64                 # целые блоки vLLM
        room = [(ROOM - self.weights(s)) // (tokens * CACHE_ROW * len(s)) for s in self.stages()]
        return self.dp * int(min(room))


if __name__ == "__main__":
    whole = Layout(1).weights(range(LAYERS))
    print(f"веса без модуля MTP: {whole / GB:.1f} ГБ, один эксперт: {EXPERT / 1e6:.1f} МБ")
    print(f"память карты для весов и кэша: {ROOM / GIB:.1f} ГиБ")
    try:
        Layout(5).weights(range(LAYERS))
    except ValueError as error:
        print(error)
    for layout in (Layout(8), Layout(4, pp=2), Layout(2, dp=4), Layout(1, dp=8)):
        assert layout.cards == 8
        size = [layout.weights(s) / GIB for s in layout.stages()]
        text = " и ".join(f"{x:.1f}" for x in size)
        print(f"TP {layout.tp} PP {layout.pp} DP {layout.dp}: веса {text} ГиБ, под кэш "
              f"{ROOM / GIB - max(size):.1f} ГиБ, запросов {layout.sequences()}")
    row = CACHE_ROW * LAYERS / 1024
    print(f"кэш на токен: {row:.1f} КиБ, на запрос {REQUEST} токенов: {row * REQUEST / 1024**2:.2f} ГиБ")
