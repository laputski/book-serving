"""A naive split: the size of the weights is divided by the number of cards."""

WEIGHTS_GB = 689.5      # the files of DeepSeek V3.2 in FP8
CARD_GB = 141           # NVIDIA H200 NVL


def share(cards: int) -> float:
    return WEIGHTS_GB / cards


if __name__ == "__main__":
    fewest = next(n for n in range(1, 100) if share(n) < CARD_GB)
    assert fewest == 5
    for cards in (4, fewest, 8):
        free = CARD_GB - share(cards)
        print(f"cards: {cards}, weights per card {share(cards):.1f} GB, left over {free:.1f} GB")
