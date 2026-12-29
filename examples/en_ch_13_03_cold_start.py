import math

IMAGE_GB, WEIGHTS_GB = 10.15, 9.45      # compressed image, files of Qwen3 8B FP8
STAGES = {                              # seconds: a clean node, a prepared node
    "node": (360.0, 0.0),
    "image": (IMAGE_GB / 0.08, 0.0),
    "process start": (25.0, 25.0),
    "weight delivery": (WEIGHTS_GB / 0.45, 0.0),
    "load into the card": (WEIGHTS_GB / 0.31, WEIGHTS_GB / 1.05),
    "compilation": (20.0, 5.0),
    "cache and warm-up": (2.0, 2.0),
    "graph capture": (2.0, 2.0),
}
GROWTH, PER_REPLICA = 6.0 / 900, 1.32   # documents/s gained every second; documents/s of a replica


def spare_replicas(start: float) -> int:
    return math.ceil(GROWTH * start / PER_REPLICA)


if __name__ == "__main__":
    clean = sum(before for before, _ in STAGES.values())
    prepared = sum(after for _, after in STAGES.values())
    for name, (before, after) in sorted(STAGES.items(), key=lambda item: item[1][1] - item[1][0]):
        print(f"{name}: {before:.0f} s, {before / clean:.0%}, can be saved {before - after:.0f} s")
    ready_node = clean - STAGES["node"][0]
    print(f"clean node {clean:.0f} s, node present {ready_node:.0f} s, prepared node {prepared:.0f} s")
    assert clean < 600 and ready_node < 240 and prepared < 60
    for start in (600, 240, 60):
        growth, spare = GROWTH * start, spare_replicas(start)
        print(f"start {start} s: the load grows by {growth:.1f} documents/s, spare replicas {spare}")
