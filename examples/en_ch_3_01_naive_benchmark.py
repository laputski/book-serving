"""The naive test sends a request after the previous answer and reports one average."""
# Milliseconds: an answer takes 100, and the server stands still from second 10 to 15.
SERVICE, STOP, RESUME = 100, 10_000, 15_000


def finish(start: int) -> int:
    return (RESUME if STOP <= start < RESUME else start) + SERVICE


def test(requests: int, interval: int = 0) -> list[int]:
    """Latencies. With interval = 0 the loop is closed, otherwise requests follow a schedule."""
    free, latency = 0, []
    for n in range(requests):
        sent = n * interval if interval else free
        free = finish(max(sent, free))
        latency.append(free - sent)
    return latency


if __name__ == "__main__":
    closed, scheduled = test(200), test(200, interval=200)
    for name, sample in (("closed loop", closed), ("schedule", scheduled)):
        delayed = sum(x > SERVICE for x in sample)
        print(f"{name}: mean = {sum(sample) / 200:.1f} ms, p99 = {sorted(sample)[197]} ms, "
              f"delayed {delayed} of 200, share {delayed / 2:g}%")
    print(f"the longest request: {max(closed)} ms and {max(scheduled)} ms")
    cleared = max(n * 200 + x for n, x in enumerate(scheduled) if x > SERVICE)
    print(f"the stall lasts from {STOP / 1000:g} to {RESUME / 1000:g} s, the queue clears at {cleared / 1000:g} s")
    assert sum(scheduled) > 5 * sum(closed)       # the server is the same, the sending differs
