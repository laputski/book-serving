"""Два узла и группы, которым нужны оба: размещение по одному поду и целыми группами."""
from dataclasses import dataclass

NODES = 2                 # узлы Orion с картами H200 NVL
CARDS = 4                 # карт в узле, под занимает все
HORIZON = 8 * 60          # минут наблюдения


@dataclass
class Group:
    name: str
    pods: int             # по одному поду на узел
    arrives: int          # минута создания подов
    works: int            # минут от запуска до конца
    placed: int = 0
    start: int | None = None


def place(waiting: list[Group], free: int, gang: bool) -> int:
    """Разместить ожидающие поды и вернуть число узлов, оставшихся свободными."""
    if gang:
        for g in waiting:                             # все поды группы или ни одного
            if g.pods <= free:
                g.placed, free = g.pods, free - g.pods
        return free
    queue = [(g.arrives, index, g) for g in waiting for index in range(g.placed, g.pods)]
    for _, _, g in sorted(queue, key=lambda pod: pod[:2]):
        if free:                                      # ведущие поды создаются раньше ведомых
            g.placed, free = g.placed + 1, free - 1
    return free


def simulate(groups: list[Group], gang: bool) -> tuple[float, float]:
    """Вернуть карто-часы у групп, которые ещё не работают, и свободные карто-часы."""
    free, held, idle = NODES, 0, 0
    for minute in range(HORIZON):
        free += sum(g.pods for g in groups if g.start is not None and minute == g.start + g.works)
        waiting = [g for g in groups if g.arrives <= minute and g.start is None]
        free = place(waiting, free, gang)
        for g in waiting:
            if g.placed == g.pods:
                g.start = minute
        held += CARDS * sum(g.placed for g in waiting if g.start is None)
        idle += CARDS * free
    return held / 60, idle / 60


def two_groups() -> list[Group]:
    return [Group("events", 2, 0, 120), Group("trial", 2, 0, 60)]


def small_stream() -> list[Group]:
    """Каждые полчаса приходит часовое задание на один узел, а группа приходит на 10-й минуте."""
    return [Group("events", 2, 10, 120)] + [Group("small", 1, 30 * i, 60) for i in range(8)]


def show(title: str, groups: list[Group], gang: bool) -> list[Group]:
    held, idle = simulate(groups, gang)
    print(f"{title}, {'целыми группами' if gang else 'по одному поду'}")
    for g in groups:
        if g.pods == NODES:
            print(f"  {g.name}: " + ("не запускается" if g.start is None else f"ожидание {g.start - g.arrives} мин"))
    print(f"  карто-часы: занято без работы {held:.1f}, свободно {idle:.1f}")
    return groups


if __name__ == "__main__":
    stuck = show("Две группы", two_groups(), False)
    turns = show("Две группы", two_groups(), True)
    early = show("Группа и малые задания", small_stream(), False)
    late = show("Группа и малые задания", small_stream(), True)
    assert all(g.start is None for g in stuck) and all(g.start is not None for g in turns)
    assert early[0].start is not None and late[0].start is not None and early[0].start < late[0].start
