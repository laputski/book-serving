import math

IMAGE_GB, WEIGHTS_GB = 10.15, 9.45      # сжатый образ, файлы Qwen3 8B FP8
STAGES = {                              # секунды: чистый узел, подготовленный узел
    "узел": (360.0, 0.0),
    "образ": (IMAGE_GB / 0.08, 0.0),
    "запуск процесса": (25.0, 25.0),
    "доставка весов": (WEIGHTS_GB / 0.45, 0.0),
    "загрузка в карту": (WEIGHTS_GB / 0.31, WEIGHTS_GB / 1.05),
    "компиляция": (20.0, 5.0),
    "кэш и прогрев": (2.0, 2.0),
    "запись графов": (2.0, 2.0),
}
GROWTH, PER_REPLICA = 6.0 / 900, 1.32   # прирост документов/с за секунду; документов/с на реплику


def spare_replicas(start: float) -> int:
    return math.ceil(GROWTH * start / PER_REPLICA)


if __name__ == "__main__":
    clean = sum(before for before, _ in STAGES.values())
    prepared = sum(after for _, after in STAGES.values())
    for name, (before, after) in sorted(STAGES.items(), key=lambda item: item[1][1] - item[1][0]):
        print(f"{name}: {before:.0f} с, {before / clean:.0%}, можно сократить на {before - after:.0f} с")
    ready_node = clean - STAGES["узел"][0]
    print(f"чистый узел {clean:.0f} с, узел есть {ready_node:.0f} с, подготовленный узел {prepared:.0f} с")
    assert clean < 600 and ready_node < 240 and prepared < 60
    for start in (600, 240, 60):
        growth, spare = GROWTH * start, spare_replicas(start)
        print(f"запуск {start} с: нагрузка вырастет на {growth:.1f} документа/с, запасных реплик {spare}")
