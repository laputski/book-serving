import math

WEIGHTS = 9.45          # ГБ файлов, Qwen3 8B FP8
NODE, STORE = 0.45, 2.0         # ГБ/с: приём одним узлом, отдача хранилища всем


def from_store(nodes: int) -> float:
    return max(WEIGHTS / NODE, nodes * WEIGHTS / STORE)


def by_tree(nodes: int) -> float:
    holders = rounds = 0
    while holders < nodes:              # каждый узел с полной копией передаёт её ещё одному
        holders += holders + math.floor(STORE / NODE)
        rounds += 1
    return rounds * WEIGHTS / NODE


def by_peers(nodes: int) -> float:      # нижняя граница: файлы идут мелкими частями
    return max(WEIGHTS / NODE, nodes * WEIGHTS / (STORE + nodes * NODE))


if __name__ == "__main__":
    counts = (1, 8, 32)
    # первый запуск на узлах, повторный запуск на тех же узлах
    rows = {
        "хранилище": ([from_store(n) for n in counts], [from_store(n) for n in counts]),
        "дерево": ([by_tree(n) for n in counts], [0.0] * 3),
        "обмен между узлами": ([by_peers(n) for n in counts], [0.0] * 3),
        "том из образа": ([from_store(n) for n in counts], [0.0] * 3),
        "диск, заполненный заранее": ([0.0] * 3, [0.0] * 3),
    }
    print(f"узел получает {NODE} ГБ/с, хранилище отдаёт {STORE} ГБ/с")
    print("доставка на 1, 8, 32 узла, затем повторный запуск на 32")
    for name, (first, repeat) in rows.items():
        print(f"{name}: " + ", ".join(f"{t:.0f}" for t in [*first, repeat[-1]]) + " с")
    print(f"хранилище становится пределом, начиная с {math.ceil(STORE / NODE)} узлов")
    assert by_peers(32) < by_tree(32) < from_store(32)
