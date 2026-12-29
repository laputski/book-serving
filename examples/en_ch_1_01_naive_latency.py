"""The naive calculation applies one average speed to every token of a request."""
TOKENS, SECONDS = 3_500, 8.9          # a Helix request without the queue: 3,200 tokens in, 300 out


def latency(prompt: int, answer: int) -> tuple[float, float]:
    """The time to the first token and the time of the whole request."""
    speed = TOKENS / SECONDS
    return prompt / speed, (prompt + answer) / speed


if __name__ == "__main__":
    print(f"average speed {TOKENS / SECONDS:.0f} tokens/s")
    for prompt, answer in ((3_200, 300), (300, 3_200)):
        first, whole = latency(prompt, answer)
        print(f"{prompt} in, {answer} out: first token {first:.1f} s, whole request {whole:.1f} s")
    assert latency(3_200, 300)[0] > 2     # the wrong conclusion: the card is too slow for Helix
