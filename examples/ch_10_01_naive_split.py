"""Наивное разделение: размер файла весов делится на число карт."""

WEIGHTS_GB = 689.5      # файлы DeepSeek V3.2 в FP8
CARD_GB = 141           # NVIDIA H200 NVL


def share(cards: int) -> float:
    return WEIGHTS_GB / cards


if __name__ == "__main__":
    fewest = next(n for n in range(1, 100) if share(n) < CARD_GB)
    assert fewest == 5
    for cards in (4, fewest, 8):
        free = CARD_GB - share(cards)
        print(f"карт: {cards}, весов на карту {share(cards):.1f} ГБ, остаётся {free:.1f} ГБ")
