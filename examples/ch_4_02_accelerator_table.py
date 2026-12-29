"""Характеристики ускорителей из документов производителей и производные от них величины."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Card:
    name: str
    memory: int                  # ГБ, как в документе
    gb_per_s: int                # пропускная способность памяти
    quoted: float                # трлн операций в секунду, как в документе
    divisor: int                 # во сколько раз заявлено больше плотной скорости FP8
    source: str                  # идентификатор источника в data/anchors.json

    @property
    def dense(self) -> float:
        return self.quoted / self.divisor

    def sequences(self, unit: int = 2**30) -> int:
        """Запросы по 3 500 токенов рядом с Qwen3 8B в FP8 (раздел 2.5)."""
        free = self.memory * unit * 0.92 - 1.5 * 2**30 - (6_945_767_424 + 2 * 1_244_967_936)
        return int(free // (55 * 64 * 147_456))


CARDS = (
    Card("L4", 24, 300, 242, 1, "nvidia-l4"),
    Card("RTX PRO 4500 SE", 32, 800, 811, 2, "nvidia-rtx-pro-4500-se"),
    Card("L40S", 48, 864, 733, 1, "nvidia-l40s"),
    Card("RTX PRO 6000 SE", 96, 1_597, 2_000, 2, "nvidia-rtx-pro-6000-se"),
    Card("H200 NVL", 141, 4_800, 3_341, 2, "nvidia-h200"),
    Card("MI350P", 144, 4_000, 2_300, 1, "amd-mi350p"),
    Card("B200", 180, 7_700, 9_000, 2, "nvidia-blackwell-datasheet"),
    Card("TPU7x", 192, 7_380, 4_614, 1, "google-tpu7x"),
    Card("MI355X", 288, 8_000, 5_000, 1, "amd-mi355x"),
    Card("Rubin", 288, 19_200, 17_500, 1, "nvidia-vera-rubin"),
    Card("MI455X", 432, 23_300, 20_100, 1, "amd-mi455x"),
)

if __name__ == "__main__":
    for c in CARDS:
        print(f"{c.name}: {c.dense:,.1f} трлн, {c.dense * 1000 / c.gb_per_s:.0f} операций на байт, "
              f"{c.gb_per_s / c.memory:.1f} чтений всей памяти в секунду, {c.sequences()} запросов")
    l4 = CARDS[0]
    print(f"L4, если ГБ равен 10^9 байт: {l4.sequences(10**9)} запросов")
    paths = {"HBM": 5_300, "PCIe": 64, "сеть": 50}     # MI300X, ГБ/с в одном направлении
    print("8,19 ГБ весов:", ", ".join(f"{k} {8.19 / v * 1000:.1f} мс" for k, v in paths.items()))
    print(f"MLPerf, RTX PRO 6000 SE к RTX PRO 4500: {50_453.7 / 18_800.9:.1f}, "
          f"FP8 {2_000 / 811:.1f}, память {1_597 / 800:.1f}, мощность {600 / 165:.1f}")
    assert l4.sequences() == 24
