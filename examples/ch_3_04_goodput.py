"""Кривая насыщения и goodput сервера из open_loop.py."""
import random

STEP, PER_SEQUENCE, PREFILL = 8.0, 0.25, 48.0     # мс: шаг, последовательность в нём, prefill запроса
ANSWER, PLACES = 40, 16                           # токенов в ответе, мест в батче
TTFT, TPOT, GOAL = 200.0, 20.0, 0.99              # пределы запроса в мс и целевая доля
PHRASE = 6                                        # токенов в первой фразе ответа


def serve(arrivals: list[float]) -> tuple[list[tuple[float, float]], float]:
    """TTFT и TPOT каждого запроса в мс и время окончания работы."""
    done, first, running = [(0.0, 0.0)] * len(arrivals), dict[int, float](), dict[int, int]()
    now, following = 0.0, 0
    while following < len(arrivals) or running:
        if not running:
            now = max(now, arrivals[following])
        admitted = 0
        while following < len(arrivals) and arrivals[following] <= now and len(running) < PLACES:
            running[following] = ANSWER
            following, admitted = following + 1, admitted + 1
        now += STEP + PER_SEQUENCE * len(running) + PREFILL * admitted
        for r in list(running):
            first.setdefault(r, now)
            running[r] -= 1
            if not running[r]:
                del running[r]
                done[r] = first[r] - arrivals[r], (now - first[r]) / (ANSWER - 1)
    return done, now


def run(rate: float, burstiness: float = 1.0, requests: int = 10_000) -> tuple[float, float, float]:
    """Обслужено в секунду, goodput, доля запросов в обоих пределах."""
    rng, now, arrivals = random.Random(1), 0.0, []
    for _ in range(requests):
        now += rng.gammavariate(burstiness, 1000 / (rate * burstiness))
        arrivals.append(now)
    scale = 1000 * requests / rate / now
    done, end = serve([a * scale for a in arrivals])
    good = sum(ttft <= TTFT and tpot <= TPOT for ttft, tpot in done)
    return 1000 * requests / end, 1000 * good / end, good / requests


if __name__ == "__main__":
    print(f"первая фраза: {TTFT:.0f} + {PHRASE - 1} × {TPOT:.0f} = {TTFT + (PHRASE - 1) * TPOT:.0f} мс")
    print(f"60 разговоров, реплика каждые 20 с: {60 / 20:.0f} запроса/с")
    print(f"TPOT {TPOT:.0f} мс по формуле guidellm: {(TTFT + (ANSWER - 1) * TPOT) / ANSWER} мс")
    curve = {rate: run(rate) for rate in range(1, 15)}
    for rate, (served, good, share) in curve.items():
        print(f"{rate} запросов/с: обслужено {served:.2f}, goodput {good:.2f}, доля {share:.1%}")
    highest = max(rate for rate, (_, _, share) in curve.items() if share >= GOAL)
    print(f"наибольшая частота с долей от {GOAL:.0%}: {highest} запроса/с")
    for mean, burstiness in ((3, 0.25), (1.5, 0.25), (1.5, 1)):
        print(f"{mean} запроса/с при burstiness {burstiness}: доля {run(mean, burstiness)[2]:.1%}")
    for share in (0.99, 0.95):
        print(f"доля {share:.0%}: без опозданий проходит {share ** 10:.1%} разговоров из 10 реплик")
    assert curve[14][0] > 2 * curve[14][1]
