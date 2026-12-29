"""Наивный расчёт: веса сравниваются с памятью карты."""
CARD_GIB = 24
PARAMETERS = 8_190_735_360            # Qwen3 8B


def fits(parameters: int, bits: int) -> bool:
    weights = parameters * bits / 8 / 2**30
    print(f"веса {weights:.1f} ГиБ, карта {CARD_GIB} ГиБ, свободно {CARD_GIB - weights:.1f} ГиБ")
    return weights < CARD_GIB


if __name__ == "__main__":
    assert fits(PARAMETERS, bits=16)  # о числе одновременных запросов проверка не говорит ничего
