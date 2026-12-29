"""The draft depth follows the measured acceptance rate and the number of sequences."""
from __future__ import annotations

import random
from dataclasses import dataclass

DEPTHS = (0, 1, 2, 4, 8)
Phase = tuple[str, int, float]            # name, number of sequences, acceptance rate
PHASES: tuple[Phase, ...] = (("quiet hour, standard question", 3, 0.8), ("quiet hour, conversation", 3, 0.3),
                             ("peak, standard question", 48, 0.8), ("peak, conversation", 48, 0.3))


def ms(weights: int, cache: int, sequences: int) -> float:
    """Reading weights and caches on the L40S, 1,240 tokens in every request."""
    return 1000 * (weights + cache * 1_240 * sequences) / 864e9


def round_ms(sequences: int, depth: int) -> float:
    return ms(8_190_427_136, 147_456, sequences) + depth * ms(751_566_848, 114_688, sequences)


def token_ms(alpha: float, sequences: int, depth: int) -> float:
    return round_ms(sequences, depth) / sum(alpha**i for i in range(depth + 1))


@dataclass
class Controller:
    alpha: float = 0.5                    # the initial estimate of the acceptance rate
    weight: float = 0.05                  # the weight of one observation
    margin: float = 0.05                  # a smaller gain does not justify drafting
    probe: int = 10                       # a draft that is off is tried again this often
    idle: int = 0

    def depth(self, sequences: int) -> int:
        best = min(DEPTHS, key=lambda k: token_ms(self.alpha, sequences, k))
        if token_ms(self.alpha, sequences, 0) < (1 + self.margin) * token_ms(self.alpha, sequences, best):
            self.idle += 1
            return 1 if self.idle % self.probe == 0 else 0
        return best

    def observe(self, depth: int, accepted: int) -> None:
        checked = min(accepted + 1, depth)                # tokens after the first rejected one are not judged
        for i in range(checked):
            self.alpha += self.weight * ((1.0 if i < accepted else 0.0) - self.alpha)


def run(phases: tuple[Phase, ...], fixed: int | None, rounds: int = 2_000) -> tuple[list[float], list[float]]:
    """Mean time per token and mean depth in every phase."""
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
    table["adaptive"], chosen = run(PHASES, None)
    for label, times in table.items():
        print(f"depth {label}: " + ", ".join(f"{t:.1f}" for t in times) + " ms")
    print("mean depth: " + ", ".join(f"{d:.1f}" for d in chosen))
    for i in range(len(PHASES)):
        best = min(times[i] for label, times in table.items() if label.isdigit())
        assert table["adaptive"][i] < 1.10 * best
