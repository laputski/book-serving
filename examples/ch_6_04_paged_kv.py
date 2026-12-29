"""Страничный KV-кэш: блоки выдаются по мере роста последовательности."""
from itertools import cycle

CACHE_GIB, TOKEN_BYTES = 11.79, 147_456                       # карта и модель из главы 2
PROFILE = [(600, 80), (1_500, 250), (900, 120), (2_500, 400), (6_000, 300)]


class BlockPool:
    """Распределитель блоков с таблицей блоков для каждой последовательности."""

    def __init__(self, blocks: int, size: int) -> None:
        self.size = size
        self.free = list(range(blocks))
        self.tables: dict[str, list[int]] = {}
        self.tokens: dict[str, int] = {}

    def grow(self, name: str, tokens: int) -> bool:
        """Доводит длину до tokens. Если блоков не хватает, ничего не меняет."""
        table = self.tables.get(name, [])
        need = -(-tokens // self.size) - len(table)
        if need > len(self.free):
            return False
        self.tables[name] = table + [self.free.pop(0) for _ in range(need)]
        self.tokens[name] = tokens
        return True

    def release(self, name: str) -> None:
        self.free += self.tables.pop(name)
        del self.tokens[name]

    def empty(self) -> float:
        """Доля пустых мест в выданных блоках."""
        return 1 - sum(self.tokens.values()) / (self.size * sum(map(len, self.tables.values())))


def admit(pool: BlockPool, reserve: int = 0) -> int:
    """Принимает запросы, пока хватает блоков. reserve: сколько токенов резервировать сразу."""
    for i, (prompt, answer) in enumerate(cycle(PROFILE)):
        if not pool.grow(str(i), reserve or prompt + answer):
            return i
        pool.tokens[str(i)] = prompt + answer
    raise AssertionError


if __name__ == "__main__":
    small = BlockPool(blocks=12, size=64)
    for name, tokens in (("A", 200), ("B", 150), ("C", 100), ("A", 260)):
        small.grow(name, tokens)
    small.release("B")
    small.grow("C", 330)
    for name, table in small.tables.items():
        print(f"{name}: {small.tokens[name]} токенов, блоки {table}")
    print(f"свободны {small.free}, пустых мест {small.empty():.0%}")

    for size in (16, 64, 256):
        blocks = int(CACHE_GIB * 2**30 // (size * TOKEN_BYTES))
        pool = BlockPool(blocks, size)
        count = admit(pool)
        print(f"блок {size}: блоков {blocks:,}, последовательностей {count}, пустых мест {pool.empty():.1%}")
    whole = BlockPool(int(CACHE_GIB * 2**30 // (64 * TOKEN_BYTES)), 64)
    reserved = admit(whole, reserve=8_192)
    print(f"резерв 8,192 токенов: последовательностей {reserved}, пустых мест {whole.empty():.0%}")
    assert count > 3 * reserved
