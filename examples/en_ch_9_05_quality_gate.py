"""The quality gate: paired comparison of the original and the quantised model."""
from dataclasses import dataclass
from math import ceil, comb, sqrt
from statistics import NormalDist

Z95 = NormalDist().inv_cdf(0.95)                      # one-sided 95% bound


@dataclass(frozen=True)
class Paired:
    category: str
    tasks: int
    lost: int                                         # the original is right, the candidate is wrong
    gained: int                                       # the candidate is right, the original is wrong
    margin: float                                     # the largest acceptable loss, a share of tasks
    critical: bool = False


def loss_bounds(p: Paired) -> tuple[float, float]:
    """Wald interval of the paired difference with the Bonett–Price adjustment."""
    n = p.tasks + 2
    lost, gained = (p.lost + 1) / n, (p.gained + 1) / n
    half = Z95 * sqrt((lost + gained - (lost - gained) ** 2) / n)
    return lost - gained - half, lost - gained + half


def mcnemar(lost: int, gained: int) -> float:
    """Exact two-sided p-value: would a fair coin split the differing tasks like this?"""
    n = lost + gained
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(lost, gained) + 1)) / 2**n)


def decide(results: list[Paired]) -> tuple[str, list[str]]:
    verdict, reasons = "release", []
    for p in results:
        low, high = loss_bounds(p)
        if high <= p.margin:
            continue
        if low > 0 or p.critical:                     # a proven loss, or an unproven critical category
            verdict = "reject"
        elif verdict == "release":
            verdict = "collect more tasks"
        reasons.append(f"{p.category}: loss up to {high:.1%}, allowed {p.margin:.0%}")
    return verdict, reasons


def tasks_for_margin(margin: float, differing: float, power: float = 0.8) -> int:
    """Tasks needed to confirm the margin when the true loss is zero."""
    return ceil((Z95 + NormalDist().inv_cdf(power)) ** 2 * differing / margin**2)


def power(tasks: int, lost: float, gained: float) -> float:
    """Probability that McNemar's test finds the loss at the 5% level."""
    total, differing = 0.0, lost + gained
    for n in range(tasks + 1):
        p_n = comb(tasks, n) * differing**n * (1 - differing) ** (tasks - n)
        if p_n < 1e-12:
            continue
        for k in range(n // 2 + 1):                   # k tasks gained, n - k lost
            if mcnemar(n - k, k) > 0.05:
                break
            total += p_n * comb(n, k) * (gained / differing) ** k * (lost / differing) ** (n - k)
    return total


# Invented counts that show how the gate decides
EXAMPLE = [Paired("reason for rejection", 600, 27, 24, 0.03),
           Paired("long inspection log", 300, 19, 6, 0.03),
           Paired("structured answer", 300, 4, 5, 0.03),
           Paired("pressure safety", 300, 2, 1, 0.02, critical=True)]

if __name__ == "__main__":
    pooled = Paired("all tasks", sum(p.tasks for p in EXAMPLE), sum(p.lost for p in EXAMPLE),
                    sum(p.gained for p in EXAMPLE), 0.03)
    for p in (pooled, *EXAMPLE):
        low, high = loss_bounds(p)
        print(f"{p.category}: {p.tasks} tasks, {p.lost} / {p.gained}, loss {(p.lost - p.gained) / p.tasks:.1%}, "
              f"from {low:.1%} to {high:.1%}, p = {mcnemar(p.lost, p.gained):.3f}")
    for name, results in (("average only", [pooled]), ("by category", EXAMPLE)):
        verdict, reasons = decide(results)
        print(f"{name}: {verdict}", *reasons, sep="; ")
    for margin in (0.01, 0.02, 0.03, 0.05):
        print(f"margin {margin:.0%}: " + ", ".join(
            f"{tasks_for_margin(margin, d)} tasks ({d:.0%})" for d in (0.05, 0.10, 0.20)))
    print(f"no differing task in 100: loss up to {loss_bounds(Paired('', 100, 0, 0, 0))[1]:.1%}, "
          f"in 200: {loss_bounds(Paired('', 200, 0, 0, 0))[1]:.1%}")
    for loss in (0.03, 0.05, 0.08, 0.10):             # 10% of tasks differ
        found = [f"{power(n, 0.05 + loss / 2, 0.05 - loss / 2):.0%}" for n in (200, 600)]
        print(f"true loss {loss:.0%}: found by 200 tasks in {found[0]}, "
              f"by 600 tasks in {found[1]} of cases")
    even = loss_bounds(Paired("", 200, 10, 10, 0))
    print(f"200 tasks, 10 lost and 10 gained: {even[0]:.1%} … {even[1]:.1%}")
    assert decide([pooled])[0] == "release" and decide(EXAMPLE)[0] == "reject"
