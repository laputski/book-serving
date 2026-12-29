"""Загрузить префикс или вычислить заново: сравнение по скорости канала."""
from dataclasses import dataclass

BYTES_PER_TOKEN = 147_456             # KV-кэш Qwen3 8B, 16 бит, глава 2
L4_PREFILL = 0.0613                   # мс на токен, глава 6
START_DELAY = 10.0                    # допущение: поиск, открытие файла, постановка в очередь, мс


@dataclass(frozen=True)
class Card:
    name: str
    prefill: float                    # мс на токен
    host: float                       # ГБ/с от памяти узла к карте, одно направление


@dataclass(frozen=True)
class Tier:
    name: str
    bandwidth: float                  # ГБ/с = 10^9 байт в секунду


# Prefill ограничен вычислениями, поэтому его время обратно скорости FP8 (242 и 1 670,5 трлн операций/с).
CARDS = (Card("L4", L4_PREFILL, 64 / 2), Card("H200 NVL", L4_PREFILL * 242 / 1_670.5, 128 / 2))
OTHERS = (Tier("сеть 100 Гбит/с", 100 / 8), Tier("накопитель", 6.8), Tier("сеть 10 Гбит/с", 10 / 8))


def load_ms(tokens: int, tier: Tier) -> float:
    return tokens * BYTES_PER_TOKEN / (tier.bandwidth * 1e9) * 1e3


def break_even(card: Card) -> float:
    """Скорость канала в ГБ/с, при которой загрузка и вычисление занимают одно время."""
    return BYTES_PER_TOKEN / (card.prefill * 1e-3) / 1e9


def shortest(card: Card, tier: Tier) -> float:
    """Префикс, с которого загрузка окупается, если у неё есть постоянная задержка."""
    gain = card.prefill - load_ms(1, tier)
    return START_DELAY / gain if gain > 0 else float("inf")


if __name__ == "__main__":
    prefix = 4_096
    print(f"префикс {prefix:,} токенов, {prefix * BYTES_PER_TOKEN / 1e6:.0f} МБ")
    for card in CARDS:
        tiers = (Tier("память узла", card.host), *OTHERS)
        speed = break_even(card)
        print(f"{card.name}: вычислить {prefix * card.prefill:.1f} мс, "
              f"порог {speed:.1f} ГБ/с или {speed * 8:.0f} Гбит/с")
        for tier in tiers:
            loaded = load_ms(prefix, tier)
            pays = shortest(card, tier)
            print(f"  {tier.name}, {tier.bandwidth:.4g} ГБ/с: загрузить {loaded:.1f} мс, "
                  + ("не окупается" if pays == float("inf") else f"окупается с {pays:,.0f} токенов"))
            assert (loaded < prefix * card.prefill) == (tier.bandwidth > speed)

    # 64 диалога из block_hash_cache: блоки рабочего набора, токены prefill на запрос.
    needed, recomputed, unavoidable = 6_225, 3_264, 433
    host = Tier("память узла", CARDS[0].host)
    moved = load_ms(recomputed - unavoidable, host)
    print(f"рабочий набор 64 диалогов {needed * 64 * BYTES_PER_TOKEN / 1e9:.1f} ГБ, "
          f"в 1 ГБ помещается {1e9 / BYTES_PER_TOKEN:,.0f} токенов")
    print(f"запрос без выгрузки {recomputed * L4_PREFILL:.0f} мс, с памятью узла "
          f"{unavoidable * L4_PREFILL:.0f} + {moved:.0f} = {unavoidable * L4_PREFILL + moved:.0f} мс")
