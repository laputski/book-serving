"""Сколько времени занимают обмены между картами за один шаг DeepSeek V3.2."""
from dataclasses import dataclass

STATE = 7168 * 2                        # байт на токен: вектор состояния слоя в BF16
REDUCTIONS = 2 * 61                     # два суммирования в каждом слое
ALWAYS_READ, EXPERTS = 19.8e9, 653.9e9  # байт весов без экспертов и байт экспертов
ACTIVE = 37e9                           # параметров участвует в расчёте одного токена
MEMORY, FP8 = 4_800e9, 1_670.5e12       # карта H200 NVL из главы 4
BASE = 6.6e-6                           # запуск операции, модель NCCL 2.32.7


@dataclass(frozen=True)
class Link:
    name: str
    speed: float                        # байт в секунду в одном направлении
    hop: float                          # задержка одной передачи, с


NVLINK = Link("NVLink", 450e9, 0.6e-6)
PCIE = Link("PCIe 5.0 x16", 64e9, 1.0e-6)
NETWORKS = [Link(f"{ports} x {rate} Гбит/с", ports * rate / 8 * 1e9, 2.7e-6)
            for ports, rate in ((1, 100), (1, 200), (1, 400), (4, 400))]


def all_reduce(size: float, cards: int, inside: Link, between: Link | None = None) -> float:
    """Кольцо: 2(n - 1) передач по size / n байт. Скорость задаёт самое медленное соединение."""
    hops = 2 * (cards - 1)
    latency = BASE + hops * inside.hop
    if between:                         # два узла: две передачи идут по сети
        latency += 2 * (between.hop - inside.hop)
    return latency + hops * size / cards / (between or inside).speed


def decode_read(batch: int) -> float:
    """Байт весов, которые читает шаг: часть экспертов не выбрал ни один токен."""
    return ALWAYS_READ + EXPERTS * (1 - (1 - 8 / 256) ** batch)


def wide(tokens: int, work: float, net: Link) -> tuple[float, float]:
    """TP 8: расчёт и обмены, с."""
    return work / 8, REDUCTIONS * all_reduce(tokens * STATE, 8, NVLINK, net)


def staged(tokens: int, work: float, net: Link, inside: Link = NVLINK) -> tuple[float, float]:
    """TP 4 PP 2: ступени работают по очереди, состояние один раз идёт по сети."""
    hand_over = BASE + net.hop + tokens * STATE / net.speed
    return work / 4, REDUCTIONS * all_reduce(tokens * STATE, 4, inside) + hand_over


if __name__ == "__main__":
    ACTIVE_ANSWERS, PROMPT, ANSWER = 128, 6_000, 300
    prompt_work = 2 * ACTIVE * PROMPT / FP8
    print("; ".join(f"{link.name}: {link.speed / 1e9:g} ГБ/с" for link in (NVLINK, PCIE, *NETWORKS)))
    for net in NETWORKS:
        print(net.name)
        for name, layout, batches in (("TP 8", wide, 1), ("TP 4 PP 2", staged, 2)):
            batch = ACTIVE_ANSWERS // batches
            step, talk = layout(batch, decode_read(batch) / MEMORY, net)
            prefill, prefill_talk = layout(PROMPT, prompt_work, net)
            total, first = step + talk, prefill + prefill_talk
            request = (first + ANSWER * total / batch) / batches
            print(f"  {name}: decode {step * 1e3:.1f} + {talk * 1e3:.1f} = {total * 1e3:.1f} мс, доля обменов {talk / total:.0%}; "
                  f"prefill {prefill * 1e3:.0f} + {prefill_talk * 1e3:.0f} = {first * 1e3:.0f} мс, доля обменов {prefill_talk / first:.0%}; "
                  f"на запрос {request * 1e3:.0f} мс")
    seen = "; ".join(f"{batch}: {(decode_read(batch) - ALWAYS_READ) / EXPERTS:.0%}" for batch in (1, 64, 128))
    print(f"доля экспертов, которую читает шаг при батче {seen}")
    for inside in (NVLINK, PCIE):
        one = all_reduce(64 * STATE, 4, inside), all_reduce(PROMPT * STATE, 4, inside)
        print(f"{inside.name}: одно суммирование на четырёх картах {one[0] * 1e6:.1f} мкс при decode, "
              f"{one[1] * 1e3:.2f} мс при prefill; за проход {REDUCTIONS * one[0] * 1e3:.1f} и {REDUCTIONS * one[1] * 1e3:.0f} мс")
    net = NETWORKS[2]
    one = all_reduce(128 * STATE, 8, NVLINK, net), all_reduce(PROMPT * STATE, 8, NVLINK, net)
    print(f"{net.name}: одно суммирование на восьми картах {one[0] * 1e6:.1f} мкс при decode, {one[1] * 1e3:.2f} мс при prefill")
    print(f"состояние запроса: {PROMPT * STATE / 1e6:.0f} МБ; батча из 64: {64 * STATE / 1e6:.2f} МБ")
    assert all_reduce(PROMPT * STATE, 4, NVLINK) < all_reduce(PROMPT * STATE, 4, PCIE)
