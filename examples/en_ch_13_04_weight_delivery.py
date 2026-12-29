import math

WEIGHTS = 9.45          # GB of files, Qwen3 8B FP8
NODE, STORE = 0.45, 2.0         # GB/s: what one node receives, what the store gives to all


def from_store(nodes: int) -> float:
    return max(WEIGHTS / NODE, nodes * WEIGHTS / STORE)


def by_tree(nodes: int) -> float:
    holders = rounds = 0
    while holders < nodes:              # every node with a full copy passes it to one more node
        holders += holders + math.floor(STORE / NODE)
        rounds += 1
    return rounds * WEIGHTS / NODE


def by_peers(nodes: int) -> float:      # a lower bound: the files travel in small pieces
    return max(WEIGHTS / NODE, nodes * WEIGHTS / (STORE + nodes * NODE))


if __name__ == "__main__":
    counts = (1, 8, 32)
    # the first start on the nodes, a later start on the same nodes
    rows = {
        "store": ([from_store(n) for n in counts], [from_store(n) for n in counts]),
        "tree": ([by_tree(n) for n in counts], [0.0] * 3),
        "peers": ([by_peers(n) for n in counts], [0.0] * 3),
        "image volume": ([from_store(n) for n in counts], [0.0] * 3),
        "disk filled in advance": ([0.0] * 3, [0.0] * 3),
    }
    print(f"one node receives {NODE} GB/s, the store gives {STORE} GB/s")
    print("delivery to 1, 8, 32 nodes, then a repeated start on 32")
    for name, (first, repeat) in rows.items():
        print(f"{name}: " + ", ".join(f"{t:.0f}" for t in [*first, repeat[-1]]) + " s")
    print(f"the store is the limit from {math.ceil(STORE / NODE)} nodes on")
    assert by_peers(32) < by_tree(32) < from_store(32)
