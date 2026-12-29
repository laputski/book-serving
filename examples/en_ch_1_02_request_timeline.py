"""The timeline of one Helix request on a card that reaches its speed bounds."""
from dataclasses import dataclass

PREFILL_SPEED = 16_300                # input tokens per second, the bound from Section 1.4
STEP = 0.029                          # seconds per decode step for one sequence, the same section


@dataclass(frozen=True)
class Timeline:
    """All moments are in seconds after the arrival of the request."""
    queue: float
    prefill: float
    answer: int                       # tokens in the answer

    def token(self, number: int) -> float:
        """When token number 1, 2, … of the answer is ready."""
        return self.queue + self.prefill + (number - 1) * STEP


def timeline(prompt: int, answer: int, queue: float = 0.0) -> Timeline:
    return Timeline(queue, prompt / PREFILL_SPEED, answer)


if __name__ == "__main__":
    helix = timeline(prompt=3_200, answer=300, queue=0.150)     # the wait in the queue is assumed
    first, last = helix.token(1), helix.token(300)
    print(f"queue {helix.queue * 1000:.0f} ms, prefill {helix.prefill * 1000:.0f} ms, step {STEP * 1000:.0f} ms")
    print(f"token 1 at {first * 1000:.0f} ms, token 2 at {helix.token(2) * 1000:.0f} ms, token 300 at {last:.2f} s")
    print(f"decode: {helix.answer - 1} steps, {last - first:.2f} s, {(last - first) / last:.0%} of the request")
    for prompt, answer in ((3_200, 300), (300, 3_200)):
        alone = timeline(prompt, answer)
        print(f"{prompt} in, {answer} out, no queue: first token {alone.token(1) * 1000:.0f} ms, "
              f"whole request {alone.token(answer):.1f} s")
    assert first < 2                                             # the Helix requirement
    assert timeline(300, 3_200).token(3_200) > 10 * timeline(3_200, 300).token(300)
