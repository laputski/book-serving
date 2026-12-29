"""The naive calculation compares the weights with the memory of the card."""
CARD_GIB = 24
PARAMETERS = 8_190_735_360            # Qwen3 8B


def fits(parameters: int, bits: int) -> bool:
    weights = parameters * bits / 8 / 2**30
    print(f"weights {weights:.1f} GiB, card {CARD_GIB} GiB, free {CARD_GIB - weights:.1f} GiB")
    return weights < CARD_GIB


if __name__ == "__main__":
    assert fits(PARAMETERS, bits=16)  # the check says nothing about the number of simultaneous requests
