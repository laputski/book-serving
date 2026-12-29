"""Дерево префиксов: ребро хранит несколько токенов, узлы делятся, удаляются только листья."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

BLOCK = 64                            # для сравнения с кэшем на блоках
type Tokens = list[str]


@dataclass
class Node:
    tokens: Tokens                    # фрагмент между родителем и этим узлом
    parent: Node | None = None
    children: dict[str, Node] = field(default_factory=dict)    # ключ: первый токен фрагмента
    refs: int = 0                     # сколько работающих последовательностей держат узел
    used: int = 0                     # когда узел понадобился в последний раз


def common(a: Tokens, b: Tokens) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


class RadixTree:
    def __init__(self, capacity: int) -> None:
        self.root, self.capacity, self.size, self.clock = Node([]), capacity, 0, count(1)

    def match(self, tokens: Tokens) -> tuple[Node, int]:
        """Самый глубокий узел общего префикса; совпадение внутри ребра делит узел."""
        node, done, now = self.root, 0, next(self.clock)
        while done < len(tokens) and (child := node.children.get(tokens[done])):
            length = common(child.tokens, tokens[done:])
            if length < len(child.tokens):
                child = self.split(child, length)
            child.used, node, done = now, child, done + length
        return node, done

    def split(self, node: Node, length: int) -> Node:
        """Общее начало становится новым родителем, остаток остаётся в старом узле."""
        assert node.parent is not None
        top = Node(node.tokens[:length], node.parent, refs=node.refs, used=node.used)
        node.parent.children[top.tokens[0]] = top
        node.tokens, node.parent = node.tokens[length:], top
        top.children[node.tokens[0]] = node
        return top

    def insert(self, tokens: Tokens) -> int:
        """Добавляет недостающий остаток и возвращает число найденных токенов."""
        node, done = self.match(tokens[:-1])                   # последний токен вычисляется всегда
        self.hold(node, +1)
        self.evict(len(tokens) - done)
        self.hold(node, -1)
        rest = tokens[done:]
        if rest[0] in node.children:                           # найден весь запрос, кроме последнего токена
            return done
        node.children[rest[0]] = Node(rest, node, used=next(self.clock))
        self.size += len(rest)
        return done

    def hold(self, node: Node | None, change: int) -> None:
        while node is not None:
            node.refs, node = node.refs + change, node.parent

    def nodes(self) -> list[Node]:
        found = [self.root]
        for node in found:
            found.extend(node.children.values())
        return found[1:]

    def evict(self, need: int) -> None:
        while self.size + need > self.capacity:
            leaves = [n for n in self.nodes() if not n.children and n.refs == 0]
            victim = min(leaves, key=lambda n: n.used)
            assert victim.parent is not None
            del victim.parent.children[victim.tokens[0]]       # опустевший родитель сам станет листом
            self.size -= len(victim.tokens)


def piece(name: str, length: int) -> Tokens:
    return [f"{name}/{i}" for i in range(length)]


def run(requests: list[Tokens], capacity: int, longest_first: bool = False) -> float:
    """Доля попаданий, если запросы стоят в очереди и выполняются по одному."""
    tree, queue, cached = RadixTree(capacity), list(requests), 0
    while queue:
        if longest_first:                                      # сначала самый длинный готовый префикс
            queue.sort(key=lambda r: -tree.match(r)[1])
        cached += tree.insert(queue.pop(0))
    return cached / sum(map(len, requests))


if __name__ == "__main__":
    company = piece("компания", 320)
    consumer, enterprise = company + piece("массовый рынок", 130), company + piece("корпоративные", 780)
    four = {"A": consumer + piece("A", 150), "B": consumer + piece("B", 150),
            "C": enterprise + piece("C", 400), "D": enterprise + piece("D", 400)}
    tree = RadixTree(100_000)
    found = {name: tree.insert(tokens) for name, tokens in four.items()}
    blocks = {name: n // BLOCK * BLOCK for name, n in found.items()}
    print(f"всего токенов {sum(map(len, four.values())):,}")
    print("дерево нашло", found, "всего", f"{sum(found.values()):,}")
    print("блоки нашли", blocks, "всего", f"{sum(blocks.values()):,}")
    print("узлы дерева", [len(n.tokens) for n in tree.nodes()], "токенов в памяти", f"{tree.size:,}")

    # Допущение: 12 аварий, по 4 вопроса инженеров к журналу каждой, вопросы пришли вперемешку.
    rules = piece("эксплуатация сети", 1_800)
    incidents = [rules + piece(f"журнал {k}", 4_100) + piece(f"авария {k}, вопрос {q}", 100)
                 for q in range(4) for k in range(12)]
    working_set = 1_800 + 12 * 4_100 + 48 * 100
    print(f"48 вопросов о 12 авариях, без повторов {working_set:,} токенов")
    for capacity in (24_000, 85_824):
        fcfs, lpm = run(incidents, capacity), run(incidents, capacity, longest_first=True)
        print(f"память {capacity:,}: по поступлению {fcfs:.1%}, сначала длинный префикс {lpm:.1%}")

    print("упражнение: вопрос 64 токена; промах обрабатывает префикс и вопрос, попадание только вопрос")
    for prefix in (512, 1_024, 2_048, 4_096, 8_192):
        print(f"  префикс {prefix:,}: промах {prefix + 64:,}, попадание 64, отношение {(prefix + 64) / 64:.0f}")
    assert found == {"A": 0, "B": 450, "C": 320, "D": 1_100}
