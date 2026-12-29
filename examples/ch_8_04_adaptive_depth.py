"""Глубина черновика выбирается по измеренной доле приёма и по числу последовательностей."""
from __future__ import annotations

import random
from dataclasses import dataclass

DEPTHS = (0, 1, 2, 4, 8)
Phase = tuple[str, int, float]            # название, число последовательностей, доля приёма
PHASES: tuple[Phase, ...] = (("тихий час, типовой вопрос", 3, 0.8), ("тихий час, разговор", 3, 0.3),
                             ("пик, типовой вопрос", 48, 0.8), ("пик, разговор", 48, 0.3))


def ms(weights: int, cache: int, sequences: int) -> float:
    """Чтение весов и кэшей на L40S, 1 240 токенов в каждом запросе."""
    return 1000 * (weights + cache * 1_240 * sequences) / 864e9


def round_ms(sequences: int, depth: int) -> float:
    return ms(8_190_427_136, 147_456, sequences) + depth * ms(751_566_848, 114_688, sequences)


def token_ms(alpha: float, sequences: int, depth: int) -> float:
    return round_ms(sequences, depth) / sum(alpha**i for i in range(depth + 1))


@dataclass
class Controller:
    alpha: float = 0.5                    # начальная оценка доли приёма
    weight: float = 0.05                  # вес одного наблюдения
    margin: float = 0.05                  # меньший выигрыш не оправдывает черновика
    probe: int = 10                       # раз в столько раундов выключенный черновик пробуют снова
    idle: int = 0

    def depth(self, sequences: int) -> int:
        best = min(DEPTHS, key=lambda k: token_ms(self.alpha, sequences, k))
        if token_ms(self.alpha, sequences, 0) < (1 + self.margin) * token_ms(self.alpha, sequences, best):
            self.idle += 1
            return 1 if self.idle % self.probe == 0 else 0
        return best

    def observe(self, depth: int, accepted: int) -> None:
        checked = min(accepted + 1, depth)                # токены после первого отклонённого не проверяются
        for i in range(checked):
            self.alpha += self.weight * ((1.0 if i < accepted else 0.0) - self.alpha)


def run(phases: tuple[Phase, ...], fixed: int | None, rounds: int = 2_000) -> tuple[list[float], list[float]]:
    """Среднее время на токен и средняя глубина в каждой фазе."""
    rng, controller = random.Random(8), Controller()
    times, depths = [], []
    for _, sequences, alpha in phases:
        spent, tokens, drafted = 0.0, 0, 0
        for _ in range(rounds):
            depth = controller.depth(sequences) if fixed is None else fixed
            accepted = 0
            while accepted < depth and rng.random() < alpha:
                accepted += 1
            controller.observe(depth, accepted)
            spent, tokens, drafted = spent + round_ms(sequences, depth), tokens + accepted + 1, drafted + depth
        times.append(spent / tokens)
        depths.append(drafted / rounds)
    return times, depths


if __name__ == "__main__":
    print("; ".join(f"{name}: n={n}, α {alpha}" for name, n, alpha in PHASES))
    table = {str(k): run(PHASES, k)[0] for k in DEPTHS}
    table["адаптивно"], chosen = run(PHASES, None)
    for label, times in table.items():
        print(f"глубина {label}: " + ", ".join(f"{t:.1f}" for t in times) + " ms")
    print("средняя глубина: " + ", ".join(f"{d:.1f}" for d in chosen))
    for i in range(len(PHASES)):
        best = min(times[i] for label, times in table.items() if label.isdigit())
        assert table["адаптивно"][i] < 1.10 * best
