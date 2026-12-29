"""A static batch: its members stay together until the longest answer is finished."""
from dataclasses import dataclass

# Milliseconds. The bounds of Chapter 1 for Qwen3 8B in FP8 on an NVIDIA L4: reading
# the weights, reading the cache of one 3,350-token sequence, prefill of one token.
STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613


def step_time(sequences: int, prefill: int = 0) -> float:
    return STEP + PER_SEQUENCE * sequences + PER_TOKEN * prefill


@dataclass(frozen=True)
class Request:
    name: str
    arrival: float                    # ms from the start of the run
    prompt: int                       # tokens of the request
    answer: int                       # tokens of the answer, unknown to the server in advance


# Our assumption about Orion's load: request and answer tokens of the five units.
PROFILE = [(600, 80), (1_500, 250), (900, 120), (2_500, 400), (6_000, 300)]
EIGHT = [Request(name, arrival * 1_000.0, *PROFILE[unit])
         for name, arrival, unit in zip("ABCDEFGH", (0, 0, 0, 0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 0, 2, 1),
                                        strict=True)]
QUEUE = [Request(str(i), 0.0, *PROFILE[i % 5]) for i in range(200)]
LAPTOP = [Request(str(i), 0.0, 256, (32, 64, 128, 256)[i % 4]) for i in range(64)]     # load of the exercise


@dataclass
class Result:
    finish: dict[str, float]          # when the client receives the answer
    idle: float                       # share of places where a step gave no useful token
    padding: float                    # share of padding among prefill tokens


def serve(requests: list[Request], places: int) -> Result:
    waiting, now = list(requests), 0.0
    finish: dict[str, float] = {}
    slots = useful = padded = 0
    while waiting:
        now = max(now, waiting[0].arrival)
        batch = [r for r in waiting if r.arrival <= now][:places]
        waiting = [r for r in waiting if r not in batch]
        longest_prompt = max(r.prompt for r in batch)
        steps = max(r.answer for r in batch)
        now += step_time(places, places * longest_prompt)      # short requests are padded
        now += (steps - 1) * step_time(places)
        finish |= {r.name: now for r in batch}
        slots += places * steps
        useful += sum(r.answer for r in batch)
        padded += places * longest_prompt
    return Result(finish, 1 - useful / slots, 1 - sum(r.prompt for r in requests) / padded)


if __name__ == "__main__":
    print(f"step: reading the weights {STEP} ms, a sequence {PER_SEQUENCE} ms, "
          f"prefill of 1,000 tokens {1_000 * PER_TOKEN:.1f} ms")
    small = serve(EIGHT, places=4)
    for r in EIGHT:
        print(f"  {r.name}: arrived {r.arrival / 1_000:.0f} s, request {r.prompt:,}, answer {r.answer}, "
              f"returned at {small.finish[r.name] / 1_000:.1f} s")
    for title, requests, places in (("8 requests, 4 places", EIGHT, 4),
                                    ("200 requests, 8 places", QUEUE, 8),
                                    ("exercise: 64 requests, 4 places", LAPTOP, 4)):
        result = serve(requests, places)
        total = max(result.finish.values())
        mean = sum(result.finish[r.name] - r.arrival for r in requests) / len(requests)
        print(f"{title}: total {total / 1_000:.1f} s, {sum(r.answer for r in requests) / total * 1_000:.0f} tokens/s, "
              f"mean end-to-end latency {mean / 1_000:.1f} s")
        print(f"  idle places {result.idle:.0%}, busy {places * (1 - result.idle):.1f} of {places}, "
              f"padding in prefill {result.padding:.0%}")
    assert small.finish["A"] == small.finish["D"]            # 80 tokens waited for 400
