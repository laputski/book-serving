"""Preemption: the blocks have run out and the last admitted sequence gives way."""
from collections import deque
from dataclasses import dataclass

STEP, PER_SEQUENCE, PER_TOKEN = 27.3, 1.65, 0.0613            # ms, as in naive_static_batching
BLOCKS, SIZE = 1_341, 64                                      # the cache from paged_kv


@dataclass
class Sequence:
    prompt: int
    answer: int
    done: int = 0                     # finished answer tokens
    blocks: int = 0
    last: float = 0.0                 # when the previous token was ready


@dataclass
class Report:
    time: float = 0.0
    tokens: int = 0
    preemptions: int = 0
    recomputed: int = 0
    pause: float = 0.0                # the longest gap inside an answer, ms
    most: int = 0                     # the largest number of sequences in a step


def blocks_for(tokens: int) -> int:
    return -(-tokens // SIZE)


def serve(load: list[tuple[int, int]], limit: int, watermark: int = 0) -> Report:
    waiting = deque(Sequence(p, a) for p, a in load)
    running: list[Sequence] = []
    free, report = BLOCKS, Report()
    while waiting or running:
        preempted, i = False, 0
        while i < len(running):                               # room for one more token of every answer
            need = blocks_for(running[i].prompt + running[i].done + 1) - running[i].blocks
            while need > free and len(running) > i:
                victim = running.pop()                        # the one admitted last is preempted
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
            prefill += tokens                                 # after a preemption this includes the unfinished answer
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
    # Our assumption: 300 overnight reports, 1,500 request tokens, 1,000 to 2,000 answer tokens.
    reports = [(1_500, 1_000 + 100 * (i * 7 % 11)) for i in range(300)]
    results = {}
    for limit, watermark in ((16, 0), (24, 0), (32, 0), (40, 0), (256, 0), (256, BLOCKS // 20)):
        r = results[limit, watermark] = serve(reports, limit, watermark)
        print(f"limit {limit}, blocks kept free {watermark}: {r.tokens / r.time * 1_000:.0f} tokens/s, "
              f"preemptions {r.preemptions}, tokens recomputed {r.recomputed:,}, "
              f"longest pause {r.pause / 1_000:.1f} s, at most {r.most}")
    r = results[256, 0]
    average = r.recomputed / r.preemptions
    print(f"one preemption: recomputing {average:,.0f} tokens, {average * PER_TOKEN:.0f} ms")
    print(f"mean sequence length {sum(map(sum, reports)) / 300:,.0f} tokens, "
          f"which fit: {BLOCKS // blocks_for(3_000)}")
    assert results[32, 0].preemptions == 0 < results[40, 0].preemptions
