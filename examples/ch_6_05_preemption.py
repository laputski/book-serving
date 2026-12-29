"""Вытеснение: блоки закончились, последняя принятая последовательность уступает место."""
from collections import deque
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # мс, как в naive_static_batching
BLOCKS, SIZE = 1_341, 64                                      # кэш из paged_kv


@dataclass
class Sequence:
    prompt: int
    answer: int
    done: int = 0                     # готовые токены ответа
    blocks: int = 0
    last: float = 0.0                 # когда готов предыдущий токен


@dataclass
class Report:
    time: float = 0.0
    tokens: int = 0
    preemptions: int = 0
    recomputed: int = 0
    pause: float = 0.0                # самый длинный промежуток внутри ответа, мс
    most: int = 0                     # наибольшее число последовательностей в шаге


def blocks_for(tokens: int) -> int:
    return -(-tokens // SIZE)


def serve(load: list[tuple[int, int]], limit: int, watermark: int = 0) -> Report:
    waiting = deque(Sequence(p, a) for p, a in load)
    running: list[Sequence] = []
    free, report = BLOCKS, Report()
    while waiting or running:
        preempted, i = False, 0
        while i < len(running):                               # каждому ответу место ещё под один токен
            need = blocks_for(running[i].prompt + running[i].done + 1) - running[i].blocks
            while need > free and len(running) > i:
                victim = running.pop()                        # вытесняется принятый последним
                free += victim.blocks
                victim.blocks = 0
                waiting.appendleft(victim)
                preempted = True
                report.preemptions += 1
                report.recomputed += victim.prompt + victim.done
            if i < len(running):
                running[i].blocks += need
                free -= need
            i += 1
        prefill = 0
        while waiting and not preempted and len(running) < limit:
            tokens = waiting[0].prompt + waiting[0].done
            if blocks_for(tokens + 1) > free - (watermark if running else 0):
                break
            sequence = waiting.popleft()
            sequence.blocks = blocks_for(tokens + 1)
            free -= sequence.blocks
            prefill += tokens                                 # после вытеснения сюда входит и начатый ответ
            running.append(sequence)
        report.time += STEP + PER_SEQUENCE * len(running) + PER_TOKEN * prefill
        report.most = max(report.most, len(running))
        for sequence in running:
            if sequence.done:
                report.pause = max(report.pause, report.time - sequence.last)
            sequence.done, sequence.last = sequence.done + 1, report.time
            report.tokens += 1
        free += sum(s.blocks for s in running if s.done == s.answer)
        running = [s for s in running if s.done < s.answer]
    return report


if __name__ == "__main__":
    # Допущение: 300 ночных отчётов, запрос 1 500 токенов, ответ от 1 000 до 2 000.
    reports = [(1_500, 1_000 + 100 * (i * 7 % 11)) for i in range(300)]
    results = {}
    for limit, watermark in ((16, 0), (24, 0), (32, 0), (40, 0), (256, 0), (256, BLOCKS // 20)):
        r = results[limit, watermark] = serve(reports, limit, watermark)
        print(f"предел {limit}, запас блоков {watermark}: {r.tokens / r.time * 1_000:.0f} токенов/с, "
              f"вытеснений {r.preemptions}, пересчитано токенов {r.recomputed:,}, "
              f"пауза до {r.pause / 1_000:.1f} с, одновременно до {r.most}")
    r = results[256, 0]
    average = r.recomputed / r.preemptions
    print(f"одно вытеснение: пересчёт {average:,.0f} токенов, {average * PER_TOKEN:.0f} мс")
    print(f"длина последовательности в среднем {sum(map(sum, reports)) / 300:,.0f} токенов, "
          f"помещается: {BLOCKS // blocks_for(3_000)}")
    assert results[32, 0].preemptions == 0 < results[40, 0].preemptions
