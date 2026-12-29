"""Weights and cache of DeepSeek V3.2 on one card under different layouts."""
from dataclasses import dataclass

GB, GIB = 1000**3, 1024**3
HIDDEN, LAYERS, DENSE, EXPERTS, HEADS, VOCAB = 7168, 61, 3, 256, 128, 129_280
# Parameters of one layer. FP8 takes one byte per parameter, BF16 takes two.
EXPERT = 3 * HIDDEN * 2048                              # three matrices of one expert
DENSE_MLP = 3 * HIDDEN * 18_432                         # layers 0, 1 and 2 have no experts
ATTENTION_SPLIT = 1536 * HEADS * 192 + 512 * HEADS * 256 + HEADS * 128 * HIDDEN
ATTENTION_COPIED = HIDDEN * (1536 + 512 + 64) + 1536 * 64 * 128 + HIDDEN * (128 + 64)
ROUTER = 2 * EXPERTS * HIDDEN                           # BF16
TABLE = 2 * VOCAB * HIDDEN                              # embeddings or output matrix, BF16

CARD = 141 * GB
ROOM = CARD * 0.92 - 1.5 * GIB                          # share and buffers of Section 2.5
CACHE_ROW = 656 + 132                                   # bytes per token and layer: MLA in FP8 and the index
REQUEST = 6_300                                         # a request of network operations with its answer


@dataclass(frozen=True)
class Layout:
    tp: int                                             # cards that share one layer
    pp: int = 1                                         # stages of the pipeline
    dp: int = 1                                         # copies of attention that share the experts

    @property
    def cards(self) -> int:
        return self.tp * self.pp * self.dp

    def stages(self) -> list[range]:
        """Layers of the stages. vLLM gives no remainder to the last stage."""
        first = -(-LAYERS // self.pp)
        return [range(LAYERS)] if self.pp == 1 else [range(first), range(first, LAYERS)]

    def weights(self, layers: range) -> float:
        """Bytes of weights on one card of the stage."""
        if HEADS % self.tp:
            raise ValueError(f"{HEADS} heads do not divide over {self.tp} cards")
        dense = sum(i < DENSE for i in layers)
        moe = len(layers) - dense
        split = len(layers) * ATTENTION_SPLIT + dense * DENSE_MLP + moe * EXPERT
        split += TABLE * ((0 in layers) + (LAYERS - 1 in layers))
        routed = moe * EXPERTS * EXPERT / (self.tp * self.dp)
        return split / self.tp + routed + len(layers) * ATTENTION_COPIED + moe * ROUTER

    def sequences(self) -> int:
        """Requests that fit the cache. With MLA every card stores the whole row."""
        tokens = -(-REQUEST // 64) * 64                 # whole blocks of vLLM
        room = [(ROOM - self.weights(s)) // (tokens * CACHE_ROW * len(s)) for s in self.stages()]
        return self.dp * int(min(room))


if __name__ == "__main__":
    whole = Layout(1).weights(range(LAYERS))
    print(f"weights without the MTP module: {whole / GB:.1f} GB, one expert: {EXPERT / 1e6:.1f} MB")
    print(f"memory of a card for weights and cache: {ROOM / GIB:.1f} GiB")
    try:
        Layout(5).weights(range(LAYERS))
    except ValueError as error:
        print(error)
    for layout in (Layout(8), Layout(4, pp=2), Layout(2, dp=4), Layout(1, dp=8)):
        assert layout.cards == 8
        size = [layout.weights(s) / GIB for s in layout.stages()]
        text = " and ".join(f"{x:.1f}" for x in size)
        print(f"TP {layout.tp} PP {layout.pp} DP {layout.dp}: weights {text} GiB, for the cache "
              f"{ROOM / GIB - max(size):.1f} GiB, requests {layout.sequences()}")
    row = CACHE_ROW * LAYERS / 1024
    print(f"cache per token: {row:.1f} KiB, per request of {REQUEST} tokens: {row * REQUEST / 1024**2:.2f} GiB")
