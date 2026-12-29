"""A decision for an L40S card from kernel log lines and DCGM metrics."""
import re
from collections import Counter, defaultdict
from enum import IntEnum


class Action(IntEnum):
    """Actions in order of severity: of several, the last one wins."""
    IGNORE = 0
    RESTART_PROCESS = 1
    RESET_LATER = 2       # in the next maintenance window
    RESET_CARD = 3        # drain the node first
    REBOOT_NODE = 4       # drain the node first
    DIAGNOSE = 5          # drain the node, a person decides
    RETURN_CARD = 6       # drain the node, contact the supplier


XID = {
    13: Action.RESTART_PROCESS, 31: Action.RESTART_PROCESS, 43: Action.IGNORE,
    48: Action.RESET_CARD, 63: Action.RESET_LATER, 64: Action.RESET_CARD,
    79: Action.RETURN_CARD,
    119: Action.RESET_CARD, 120: Action.RESET_CARD,
}
REPEATED = {13: Action.DIAGNOSE, 31: Action.DIAGNOSE, 119: Action.RETURN_CARD, 120: Action.RETURN_CARD}
NAMED_BY_DRIVER = {       # Xid 154 names the action in words
    "none": Action.IGNORE, "Drain and Reset": Action.RESET_CARD,
    "GPU Reset Required": Action.RESET_CARD, "node Reboot Required": Action.REBOOT_NODE,
}
LINE = re.compile(r"NVRM: Xid \((?:PCI:)?([0-9a-fA-F:.]+)\): (\d+)(.*)")
NEW_ACTION = re.compile(r"to 0x[0-9a-f]+ \(([^)]+)\)")


def by_log(lines: list[str]) -> dict[str, tuple[list[int], Action]]:
    """The codes and the action for every card."""
    codes: dict[str, list[int]] = defaultdict(list)
    named: dict[str, Action] = {}
    for line in lines:
        if not (found := LINE.search(line)):
            continue
        card, code, rest = found[1], int(found[2]), found[3]
        if code == 64 and "already pending" in rest:    # this row already has its replacement recorded
            continue
        codes[card].append(code)
        if code == 154 and (text := NEW_ACTION.search(rest)):
            named[card] = NAMED_BY_DRIVER.get(text[1], Action.DIAGNOSE)
    return {card: (seen, max(decide(seen), named.get(card, Action.IGNORE))) for card, seen in codes.items()}


def decide(seen: list[int]) -> Action:
    count = Counter(code for code in seen if code != 154)
    if 48 in count and 64 in count:    # the memory row could not be replaced
        return Action.RETURN_CARD
    found = [XID.get(code, Action.DIAGNOSE) for code in count]
    found += [REPEATED[code] for code, times in count.items() if times > 1 and code in REPEATED]
    return max(found, default=Action.IGNORE)


def by_metrics(throttled_share: float, remap_failed: bool) -> Action:
    """Failures without an Xid: lowered clocks and a failed row replacement."""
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
    print("overheating:", by_metrics(0.4, False).name)
    print("row not replaced:", by_metrics(0.0, True).name)

    longest = 4096 - 1200
    print(f"ordinary answer 40 tokens: {answer_seconds(40):.2f} s")
    print(f"longest answer {longest} tokens: {answer_seconds(longest):.1f} s")
    wait, route = 60, 10     # server wait and route update, s
    print(f"pause {route} s, the server waits {wait} s, the cluster {GRACE_S} s, "
          f"reserve {GRACE_S - wait - route} s")
    card_days = 16_384 * 54 / (0.587 * 419)   # Llama 3 training: cards, days, faults
    print(f"one card fault per {card_days:.0f} card-days, with three cards once in "
          f"{card_days / 3:.0f} days")
    assert [a.name for _, a in decisions.values()] == [
        "RESTART_PROCESS", "DIAGNOSE", "RETURN_CARD", "RESET_CARD", "RETURN_CARD", "REBOOT_NODE", "IGNORE",
        "RESET_LATER"]
    assert 30 < answer_seconds(longest) < wait
