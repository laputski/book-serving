"""A cache keyed by the whole prompt hits only when the prompt is repeated word for word."""
PER_TOKEN = 0.0613                    # ms per prefill token, as in chapter 6
KIB_PER_TOKEN = 144                   # KV cache of Qwen3 8B, chapter 2
COMPANY = 320                         # rules shared by the whole company, tokens

# Assumed load of Orion: the whole prompt and its beginning, which is the same in all
# prompts of a business unit (company rules, instructions, tool descriptions).
PROFILE = {"consumer": (600, 450), "enterprise": (1_500, 1_100),
           "home internet": (900, 650), "wholesale": (2_500, 1_700),
           "network operations": (6_000, 1_800)}


def piece(name: str, length: int) -> tuple[str, ...]:
    """A fragment of a prompt: the same name means the same tokens."""
    return tuple(f"{name}/{i}" for i in range(length))


def prompt(unit: str, question: str) -> tuple[str, ...]:
    total, shared = PROFILE[unit]
    return piece("company", COMPANY) + piece(unit, shared - COMPANY) + piece(f"{unit}, {question}", total - shared)


class WholePromptCache:
    def __init__(self) -> None:
        self.entries: dict[tuple[str, ...], str] = {}

    def cached_tokens(self, tokens: tuple[str, ...]) -> int:
        if tokens in self.entries:
            return len(tokens)
        self.entries[tokens] = "KV cache of the whole prompt"
        return 0


if __name__ == "__main__":
    for unit, (total, shared) in PROFILE.items():
        print(f"{unit}: prompt {total:,}, shared beginning {shared:,}, own {total - shared:,}, "
              f"repeated {shared / total:.0%}, prefill {total * PER_TOKEN:.1f} ms, "
              f"of which repeated {shared * PER_TOKEN:.1f} ms")
    cache = WholePromptCache()
    requests = [prompt(unit, f"question {i}") for i in range(20) for unit in PROFILE]
    hits = sum(cache.cached_tokens(tokens) for tokens in requests)
    tokens = sum(map(len, requests))
    repeated = 20 * sum(shared for _, shared in PROFILE.values())
    distinct = len({token for request in requests for token in request})
    print(f"{len(requests)} prompts, {tokens:,} tokens: hits {hits / tokens:.0%}, "
          f"shared beginnings {repeated / tokens:.1%}")
    print(f"prefill {tokens * PER_TOKEN / 1_000:.1f} s, repeated part {repeated * PER_TOKEN / 1_000:.1f} s, "
          f"per prompt {repeated * PER_TOKEN / len(requests):.0f} ms of {tokens * PER_TOKEN / len(requests):.0f} ms")
    print(f"the entries take {tokens * KIB_PER_TOKEN / 2**20:.1f} GiB, "
          f"without repeats {distinct * KIB_PER_TOKEN / 2**20:.1f} GiB would do")
    print(f"a prompt repeated word for word: {cache.cached_tokens(requests[0])} tokens from the cache")
    assert hits == 0 and cache.cached_tokens(requests[0]) == 600
