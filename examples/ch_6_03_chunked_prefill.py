"""Prefill по частям: длинный запрос входит в батч к семи отвечающим последовательностям."""
from dataclasses import dataclass, field

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, как в naive_static_batching


@dataclass
class Prompt:
    name: str
    tokens: int
    done: int = 0                     # сколько токенов запроса уже в кэше


@dataclass
class Trace:
    steps: list[float] = field(default_factory=list)          # длительности шагов
    first: dict[str, float] = field(default_factory=dict)     # первый токен каждого запроса


def serve(prompts: list[Prompt], running: int, budget: int, cap: int = 0) -> Trace:
    """budget — токены одного шага, cap — предел для одного запроса, 0 его снимает."""
    trace, now = Trace(), 0.0
    while any(p.done < p.tokens for p in prompts):
        left, prefill, finished = budget - running, 0, []     # сначала по токену каждому ответу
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
    print(f"обычный шаг: {STEP + PER_SEQUENCE * RUNNING:.1f} мс")
    gaps = []
    for budget in (8_192, 4_096, 2_048, 1_024, 512, 256):
        trace = serve([Prompt("длинный", LONG)], RUNNING, budget)
        gaps.append(max(trace.steps))
        print(f"бюджет {budget:,}: шагов {len(trace.steps)}, TTFT {trace.first['длинный']:,.0f} мс, "
              f"наибольший промежуток {max(trace.steps):.0f} мс")
    assert gaps == sorted(gaps, reverse=True)
    parts = serve([Prompt("длинный", LONG)], RUNNING, 1_024).steps
    print("шаги при бюджете 1 024, мс: " + ", ".join(f"{s:.0f}" for s in parts))
    # Следом за длинным запросом стоит короткий.
    for cap in (0, 1_024):
        trace = serve([Prompt("длинный", LONG), Prompt("короткий", SHORT)], RUNNING, 2_048, cap)
        title = f"{cap:,}" if cap else "нет"
        print(f"бюджет 2 048, предел на запрос {title}: "
              + ", ".join(f"TTFT {name} {ms:.0f} мс" for name, ms in trace.first.items()))
    # Узел Orion: 23 отвечающие последовательности и длинный запрос.
    for budget in (8_192, 2_048, 1_024):
        trace = serve([Prompt("длинный", LONG)], 23, budget)
        print(f"24 последовательности, бюджет {budget:,}: TTFT {trace.first['длинный']:.0f} мс, "
              f"наибольший промежуток {max(trace.steps):.0f} мс")
