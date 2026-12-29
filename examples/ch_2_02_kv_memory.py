"""Веса и KV-кэш модели Qwen3 8B при разном числе последовательностей."""
from dataclasses import dataclass

KIB, GIB = 2**10, 2**30


@dataclass(frozen=True)
class Shape:
    """Поля config.json, от которых зависит размер кэша."""
    layers: int                       # num_hidden_layers
    kv_heads: int                     # num_key_value_heads
    head_dim: int                     # head_dim


def bytes_per_token(shape: Shape, bits: int = 16) -> int:
    """Ключ и значение каждой KV-головы в каждом слое."""
    return 2 * shape.kv_heads * shape.head_dim * shape.layers * bits // 8


def cache_gib(shape: Shape, tokens: int, sequences: int = 1, bits: int = 16) -> float:
    return bytes_per_token(shape, bits) * tokens * sequences / GIB


if __name__ == "__main__":
    qwen = Shape(layers=36, kv_heads=8, head_dim=128)
    weights = 8_190_735_360 * 16 / 8 / GIB
    print(f"на токен {bytes_per_token(qwen) / KIB:.0f} КиБ, веса {weights:.1f} ГиБ")
    for tokens in (3_500, 8_000, 32_768):
        row = [f"{cache_gib(qwen, tokens, n):.1f}" for n in (1, 12, 24)]
        print(f"{tokens} токенов: " + ", ".join(row) + " ГиБ")
    for tokens in (1_280, 4_352, 8_448, 16_640, 32_256):  # размеры кэша из замера в разделе 2.6
        print(f"буфер на {tokens} токенов: {bytes_per_token(qwen) * tokens / 2**20:.0f} МиБ")
    assert bytes_per_token(qwen) == 147_456
    assert cache_gib(qwen, 32_768) == 4.5
    assert cache_gib(qwen, 8_000, 12) + weights > 24      # двенадцать запросов не помещаются в карту
