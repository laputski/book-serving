"""Ворота качества: парное сравнение исходной и квантизованной модели."""
from dataclasses import dataclass
from math import ceil, comb, sqrt
from statistics import NormalDist

Z95 = NormalDist().inv_cdf(0.95)                      # односторонняя граница 95 %


@dataclass(frozen=True)
class Paired:
    category: str
    tasks: int
    lost: int                                         # исходная права, кандидат ошибся
    gained: int                                       # кандидат прав, исходная ошиблась
    margin: float                                     # наибольшая допустимая потеря, доля задач
    critical: bool = False


def loss_bounds(p: Paired) -> tuple[float, float]:
    """Интервал Вальда для парной разности с поправкой Бонетта и Прайса."""
    n = p.tasks + 2
    lost, gained = (p.lost + 1) / n, (p.gained + 1) / n
    half = Z95 * sqrt((lost + gained - (lost - gained) ** 2) / n)
    return lost - gained - half, lost - gained + half


def mcnemar(lost: int, gained: int) -> float:
    """Точное двустороннее p: разделила бы так несовпавшие задачи честная монета?"""
    n = lost + gained
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(lost, gained) + 1)) / 2**n)


def decide(results: list[Paired]) -> tuple[str, list[str]]:
    verdict, reasons = "выпустить", []
    for p in results:
        low, high = loss_bounds(p)
        if high <= p.margin:
            continue
        if low > 0 or p.critical:                     # потеря доказана или критичная категория не подтверждена
            verdict = "отклонить"
        elif verdict == "выпустить":
            verdict = "добавить задачи"
        reasons.append(f"{p.category}: потеря до {high:.1%}, допустимо {p.margin:.0%}")
    return verdict, reasons


def tasks_for_margin(margin: float, differing: float, power: float = 0.8) -> int:
    """Сколько задач подтвердят допуск, если настоящей потери нет."""
    return ceil((Z95 + NormalDist().inv_cdf(power)) ** 2 * differing / margin**2)


def power(tasks: int, lost: float, gained: float) -> float:
    """Вероятность, что критерий Макнемара обнаружит потерю на уровне 5 %."""
    total, differing = 0.0, lost + gained
    for n in range(tasks + 1):
        p_n = comb(tasks, n) * differing**n * (1 - differing) ** (tasks - n)
        if p_n < 1e-12:
            continue
        for k in range(n // 2 + 1):                   # k задач выиграно, n - k проиграно
            if mcnemar(n - k, k) > 0.05:
                break
            total += p_n * comb(n, k) * (gained / differing) ** k * (lost / differing) ** (n - k)
    return total


# Числа придуманы, чтобы показать решение ворот
EXAMPLE = [Paired("причина брака", 600, 27, 24, 0.03),
           Paired("длинный журнал контроля", 300, 19, 6, 0.03),
           Paired("структурированный ответ", 300, 4, 5, 0.03),
           Paired("безопасность под давлением", 300, 2, 1, 0.02, critical=True)]

if __name__ == "__main__":
    pooled = Paired("все задачи", sum(p.tasks for p in EXAMPLE), sum(p.lost for p in EXAMPLE),
                    sum(p.gained for p in EXAMPLE), 0.03)
    for p in (pooled, *EXAMPLE):
        low, high = loss_bounds(p)
        print(f"{p.category}: {p.tasks} задач, {p.lost} / {p.gained}, потеря {(p.lost - p.gained) / p.tasks:.1%}, "
              f"от {low:.1%} до {high:.1%}, p = {mcnemar(p.lost, p.gained):.3f}")
    for name, results in (("только среднее", [pooled]), ("по категориям", EXAMPLE)):
        verdict, reasons = decide(results)
        print(f"{name}: {verdict}", *reasons, sep="; ")
    for margin in (0.01, 0.02, 0.03, 0.05):
        print(f"допуск {margin:.0%}: " + ", ".join(
            f"{tasks_for_margin(margin, d)} задач ({d:.0%})" for d in (0.05, 0.10, 0.20)))
    print(f"ни одной несовпавшей задачи из 100: потеря до {loss_bounds(Paired('', 100, 0, 0, 0))[1]:.1%}, "
          f"из 200: {loss_bounds(Paired('', 200, 0, 0, 0))[1]:.1%}")
    for loss in (0.03, 0.05, 0.08, 0.10):             # не совпадают 10 % задач
        found = [f"{power(n, 0.05 + loss / 2, 0.05 - loss / 2):.0%}" for n in (200, 600)]
        print(f"настоящая потеря {loss:.0%}: обнаружат 200 задач в {found[0]}, "
              f"обнаружат 600 задач в {found[1]} случаев")
    even = loss_bounds(Paired("", 200, 10, 10, 0))
    print(f"200 задач, 10 проиграно и 10 выиграно: {even[0]:.1%} … {even[1]:.1%}")
    assert decide([pooled])[0] == "выпустить" and decide(EXAMPLE)[0] == "отклонить"
