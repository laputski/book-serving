"""Chunked prefill: a long request joins seven sequences that are already answering."""
from dataclasses import dataclass, field

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # ms, as in naive_static_batching


@dataclass
class Prompt:
    name: str
    tokens: int
    done: int = 0                     # how many tokens of the request are in the cache


@dataclass
class Trace:
    steps: list[float] = field(default_factory=list)          # durations of the steps
    first: dict[str, float] = field(default_factory=dict)     # first token of every request


def serve(prompts: list[Prompt], running: int, budget: int, cap: int = 0) -> Trace:
    """budget: tokens of one step; cap: limit for one request, 0 removes it."""
    trace, now = Trace(), 0.0
    while any(p.done < p.tokens for p in prompts):
        left, prefill, finished = budget - running, 0, []     # first, one token for every answer
        for prompt in prompts:
            if left <= 0 or prompt.done == prompt.tokens:
                continue
            part = min(prompt.tokens - prompt.done, left, cap or left)
            prompt.done += part
            left -= part
            prefill += part
            if prompt.done == prompt.tokens:
                finished.append(prompt.name)
        batch = running + sum(p.done > 0 for p in prompts)
        duration = STEP + PER_SEQUENCE * batch + PER_TOKEN * prefill
        now += duration
        trace.steps.append(duration)
        trace.first |= dict.fromkeys(finished, now)
        running += len(finished)
        prompts = [p for p in prompts if p.name not in finished]
    return trace


if __name__ == "__main__":
    RUNNING, LONG, SHORT = 7, 6_000, 600
    print(f"ordinary step: {STEP + PER_SEQUENCE * RUNNING:.1f} ms")
    gaps = []
    for budget in (8_192, 4_096, 2_048, 1_024, 512, 256):
        trace = serve([Prompt("long", LONG)], RUNNING, budget)
        gaps.append(max(trace.steps))
        print(f"budget {budget:,}: steps {len(trace.steps)}, TTFT {trace.first['long']:,.0f} ms, "
              f"largest gap {max(trace.steps):.0f} ms")
    assert gaps == sorted(gaps, reverse=True)
    parts = serve([Prompt("long", LONG)], RUNNING, 1_024).steps
    print("steps at a budget of 1,024, ms: " + ", ".join(f"{s:.0f}" for s in parts))
    # A short request stands right behind the long one.
    for cap in (0, 1_024):
        trace = serve([Prompt("long", LONG), Prompt("short", SHORT)], RUNNING, 2_048, cap)
        title = f"{cap:,}" if cap else "none"
        print(f"budget 2,048, limit per request {title}: "
              + ", ".join(f"TTFT {name} {ms:.0f} ms" for name, ms in trace.first.items()))
    # The Orion node: 23 answering sequences and a long request.
    for budget in (8_192, 2_048, 1_024):
        trace = serve([Prompt("long", LONG)], 23, budget)
        print(f"24 sequences, budget {budget:,}: TTFT {trace.first['long']:.0f} ms, "
              f"largest gap {max(trace.steps):.0f} ms")
