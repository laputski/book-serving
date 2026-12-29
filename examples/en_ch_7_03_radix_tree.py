"""Prefix tree: an edge holds several tokens, nodes are split, only leaves are evicted."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

BLOCK = 64                            # for comparison with the cache on blocks
type Tokens = list[str]


@dataclass
class Node:
    tokens: Tokens                    # the fragment between the parent and this node
    parent: Node | None = None
    children: dict[str, Node] = field(default_factory=dict)    # key: the first token of the fragment
    refs: int = 0                     # how many running sequences hold the node
    used: int = 0                     # when the node was last needed


def common(a: Tokens, b: Tokens) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


class RadixTree:
    def __init__(self, capacity: int) -> None:
        self.root, self.capacity, self.size, self.clock = Node([]), capacity, 0, count(1)

    def match(self, tokens: Tokens) -> tuple[Node, int]:
        """The deepest node of the common prefix; a match that ends inside an edge splits the node."""
        node, done, now = self.root, 0, next(self.clock)
        while done < len(tokens) and (child := node.children.get(tokens[done])):
            length = common(child.tokens, tokens[done:])
            if length < len(child.tokens):
                child = self.split(child, length)
            child.used, node, done = now, child, done + length
        return node, done

    def split(self, node: Node, length: int) -> Node:
        """The common beginning becomes a new parent, the rest stays in the old node."""
        assert node.parent is not None
        top = Node(node.tokens[:length], node.parent, refs=node.refs, used=node.used)
        node.parent.children[top.tokens[0]] = top
        node.tokens, node.parent = node.tokens[length:], top
        top.children[node.tokens[0]] = node
        return top

    def insert(self, tokens: Tokens) -> int:
        """Adds the missing remainder and returns the number of tokens found."""
        node, done = self.match(tokens[:-1])                   # the last token is always computed
        self.hold(node, +1)
        self.evict(len(tokens) - done)
        self.hold(node, -1)
        rest = tokens[done:]
        if rest[0] in node.children:                           # all but the last token was found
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
            del victim.parent.children[victim.tokens[0]]       # a parent left empty becomes a leaf itself
            self.size -= len(victim.tokens)


def piece(name: str, length: int) -> Tokens:
    return [f"{name}/{i}" for i in range(length)]


def run(requests: list[Tokens], capacity: int, longest_first: bool = False) -> float:
    """Hit rate when the prompts wait in a queue and run one at a time."""
    tree, queue, cached = RadixTree(capacity), list(requests), 0
    while queue:
        if longest_first:                                      # the longest cached prefix goes first
            queue.sort(key=lambda r: -tree.match(r)[1])
        cached += tree.insert(queue.pop(0))
    return cached / sum(map(len, requests))


if __name__ == "__main__":
    company = piece("company", 320)
    consumer, enterprise = company + piece("consumer", 130), company + piece("enterprise", 780)
    four = {"A": consumer + piece("A", 150), "B": consumer + piece("B", 150),
            "C": enterprise + piece("C", 400), "D": enterprise + piece("D", 400)}
    tree = RadixTree(100_000)
    found = {name: tree.insert(tokens) for name, tokens in four.items()}
    blocks = {name: n // BLOCK * BLOCK for name, n in found.items()}
    print(f"tokens in total {sum(map(len, four.values())):,}")
    print("the tree found", found, "in total", f"{sum(found.values()):,}")
    print("blocks found", blocks, "in total", f"{sum(blocks.values()):,}")
    print("nodes of the tree", [len(n.tokens) for n in tree.nodes()], "tokens in memory", f"{tree.size:,}")

    # Assumption: 12 incidents, 4 questions from engineers about the log of each, arriving interleaved.
    rules = piece("network operations", 1_800)
    incidents = [rules + piece(f"log {k}", 4_100) + piece(f"incident {k}, question {q}", 100)
                 for q in range(4) for k in range(12)]
    working_set = 1_800 + 12 * 4_100 + 48 * 100
    print(f"48 questions about 12 incidents, {working_set:,} tokens without repeats")
    for capacity in (24_000, 85_824):
        fcfs, lpm = run(incidents, capacity), run(incidents, capacity, longest_first=True)
        print(f"memory {capacity:,}: in order of arrival {fcfs:.1%}, longest prefix first {lpm:.1%}")

    print("exercise: a question of 64 tokens; a miss processes prefix and question, a hit only the question")
    for prefix in (512, 1_024, 2_048, 4_096, 8_192):
        print(f"  prefix {prefix:,}: miss {prefix + 64:,}, hit 64, ratio {(prefix + 64) / 64:.0f}")
    assert found == {"A": 0, "B": 450, "C": 320, "D": 1_100}
