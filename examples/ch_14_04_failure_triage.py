"""Решение по карте L40S из строк журнала ядра и метрик DCGM."""
import re
from collections import Counter, defaultdict
from enum import IntEnum


class Action(IntEnum):
    """Действия по возрастанию тяжести: из нескольких выбирают последнее."""
    IGNORE = 0
    RESTART_PROCESS = 1
    RESET_LATER = 2       # в ближайшее окно обслуживания
    RESET_CARD = 3        # сначала вывести узел
    REBOOT_NODE = 4       # сначала вывести узел
    DIAGNOSE = 5          # вывести узел, решает человек
    RETURN_CARD = 6       # вывести узел, обратиться к поставщику


XID = {
    13: Action.RESTART_PROCESS, 31: Action.RESTART_PROCESS, 43: Action.IGNORE,
    48: Action.RESET_CARD, 63: Action.RESET_LATER, 64: Action.RESET_CARD,
    79: Action.RETURN_CARD,
    119: Action.RESET_CARD, 120: Action.RESET_CARD,
}
REPEATED = {13: Action.DIAGNOSE, 31: Action.DIAGNOSE, 119: Action.RETURN_CARD, 120: Action.RETURN_CARD}
NAMED_BY_DRIVER = {       # Xid 154 называет действие словами
    "none": Action.IGNORE, "Drain and Reset": Action.RESET_CARD,
    "GPU Reset Required": Action.RESET_CARD, "node Reboot Required": Action.REBOOT_NODE,
}
LINE = re.compile(r"NVRM: Xid \((?:PCI:)?([0-9a-fA-F:.]+)\): (\d+)(.*)")
NEW_ACTION = re.compile(r"to 0x[0-9a-f]+ \(([^)]+)\)")


def by_log(lines: list[str]) -> dict[str, tuple[list[int], Action]]:
    """Коды и действие для каждой карты."""
    codes: dict[str, list[int]] = defaultdict(list)
    named: dict[str, Action] = {}
    for line in lines:
        if not (found := LINE.search(line)):
            continue
        card, code, rest = found[1], int(found[2]), found[3]
        if code == 64 and "already pending" in rest:    # замена этой строки уже назначена
            continue
        codes[card].append(code)
        if code == 154 and (text := NEW_ACTION.search(rest)):
            named[card] = NAMED_BY_DRIVER.get(text[1], Action.DIAGNOSE)
    return {card: (seen, max(decide(seen), named.get(card, Action.IGNORE))) for card, seen in codes.items()}


def decide(seen: list[int]) -> Action:
    count = Counter(code for code in seen if code != 154)
    if 48 in count and 64 in count:    # строку памяти заменить не удалось
        return Action.RETURN_CARD
    found = [XID.get(code, Action.DIAGNOSE) for code in count]
    found += [REPEATED[code] for code, times in count.items() if times > 1 and code in REPEATED]
    return max(found, default=Action.IGNORE)


def by_metrics(throttled_share: float, remap_failed: bool) -> Action:
    """Отказы без Xid: снижение частоты и неудачная замена строки."""
    if remap_failed:
        return Action.RETURN_CARD
    return Action.DIAGNOSE if throttled_share > 0.1 else Action.IGNORE


def answer_seconds(tokens: int, ttft_s: float = 0.2, tpot_s: float = 0.02) -> float:
    return ttft_s + (tokens - 1) * tpot_s


GRACE_S = 90              # terminationGracePeriodSeconds
LOG = """\
kernel: NVRM: Xid (PCI:0000:17:00): 31, pid=4121
kernel: NVRM: Xid (PCI:0000:3b:00): 13, pid=977
kernel: NVRM: Xid (PCI:0000:3b:00): 13, pid=1412
kernel: NVRM: Xid (PCI:0000:5a:00): 79, GPU has fallen off the bus.
kernel: NVRM: Xid (PCI:0000:65:00): 48, pid=2210
kernel: NVRM: Xid (PCI:0000:65:00): 63, pid=2210
kernel: NVRM: Xid (PCI:0000:98:00): 48, pid=3301
kernel: NVRM: Xid (PCI:0000:98:00): 64, pid=3301
kernel: NVRM: Xid (PCI:0000:b1:00): 119, pid=88
kernel: NVRM: Xid (PCI:0000:b1:00): 154, GPU recovery action changed from 0x0 (none) to 0x2 (node Reboot Required)
kernel: NVRM: Xid (PCI:0000:ca:00): 43, pid=5150
kernel: NVRM: Xid (PCI:0000:d8:00): 63, pid=6021
kernel: NVRM: Xid (PCI:0000:d8:00): 64, already pending remapping
kernel: usb 1-2: new high-speed USB device
"""

if __name__ == "__main__":
    decisions = by_log(LOG.splitlines())
    for card, (seen, action) in decisions.items():
        print(f"{card}  {'+'.join(map(str, seen)):8} {action.name}")
    print("перегрев:", by_metrics(0.4, False).name)
    print("строка не заменена:", by_metrics(0.0, True).name)

    longest = 4096 - 1200
    print(f"обычный ответ 40 токенов: {answer_seconds(40):.2f} с")
    print(f"самый длинный ответ {longest} токенов: {answer_seconds(longest):.1f} с")
    wait, route = 60, 10     # ожидание сервера и обновление маршрутов, с
    print(f"пауза {route} с, сервер ждёт {wait} с, кластер {GRACE_S} с, "
          f"запас {GRACE_S - wait - route} с")
    card_days = 16_384 * 54 / (0.587 * 419)   # обучение Llama 3: карты, сутки, отказы
    print(f"один отказ карты на {card_days:.0f} карто-суток, у трёх карт раз в "
          f"{card_days / 3:.0f} сут.")
    assert [a.name for _, a in decisions.values()] == [
        "RESTART_PROCESS", "DIAGNOSE", "RETURN_CARD", "RESET_CARD", "RETURN_CARD", "REBOOT_NODE", "IGNORE",
        "RESET_LATER"]
    assert 30 < answer_seconds(longest) < wait
