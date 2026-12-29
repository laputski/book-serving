"""Two nodes and groups that need both: placement pod by pod and by whole groups."""
from dataclasses import dataclass

NODES = 2                 # H200 NVL nodes of Orion
CARDS = 4                 # cards in a node, a pod takes all of them
HORIZON = 8 * 60          # minutes observed


@dataclass
class Group:
    name: str
    pods: int             # one pod per node
    arrives: int          # minute in which the pods are created
    works: int            # minutes from the start to the end
    placed: int = 0
    start: int | None = None


def place(waiting: list[Group], free: int, gang: bool) -> int:
    """Put waiting pods on free nodes; return how many nodes stay free."""
    if gang:
        for g in waiting:                             # all pods of a group or none
            if g.pods <= free:
                g.placed, free = g.pods, free - g.pods
        return free
    queue = [(g.arrives, index, g) for g in waiting for index in range(g.placed, g.pods)]
    for _, _, g in sorted(queue, key=lambda pod: pod[:2]):
        if free:                                      # leaders are created before the workers
            g.placed, free = g.placed + 1, free - 1
    return free


def simulate(groups: list[Group], gang: bool) -> tuple[float, float]:
    """Return card-hours held by groups that do not work yet and card-hours left free."""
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
    """A one-node job of an hour arrives every half hour, the group arrives in minute 10."""
    return [Group("events", 2, 10, 120)] + [Group("small", 1, 30 * i, 60) for i in range(8)]


def show(title: str, groups: list[Group], gang: bool) -> list[Group]:
    held, idle = simulate(groups, gang)
    print(f"{title}, {'whole groups' if gang else 'pod by pod'}")
    for g in groups:
        if g.pods == NODES:
            print(f"  {g.name}: " + ("never starts" if g.start is None else f"waits {g.start - g.arrives} min"))
    print(f"  held without work {held:.1f} card-hours, free {idle:.1f} card-hours")
    return groups


if __name__ == "__main__":
    stuck = show("Two groups", two_groups(), False)
    turns = show("Two groups", two_groups(), True)
    early = show("Group and small jobs", small_stream(), False)
    late = show("Group and small jobs", small_stream(), True)
    assert all(g.start is None for g in stuck) and all(g.start is not None for g in turns)
    assert early[0].start is not None and late[0].start is not None and early[0].start < late[0].start
