"""How long the exchanges between cards take in one step of DeepSeek V3.2."""
from dataclasses import dataclass

STATE = 7168 * 2                        # bytes per token: the hidden state of a layer in BF16
REDUCTIONS = 2 * 61                     # two all-reduces in every layer
ALWAYS_READ, EXPERTS = 19.8e9, 653.9e9  # bytes of weights without experts, and of experts
ACTIVE = 37e9                           # parameters take part in computing one token
MEMORY, FP8 = 4_800e9, 1_670.5e12       # the H200 NVL card of Chapter 4
BASE = 6.6e-6                           # start of an operation, NCCL 2.32.7 cost model


@dataclass(frozen=True)
class Link:
    name: str
    speed: float                        # bytes per second in one direction
    hop: float                          # latency of one transfer, s


NVLINK = Link("NVLink", 450e9, 0.6e-6)
PCIE = Link("PCIe 5.0 x16", 64e9, 1.0e-6)
NETWORKS = [Link(f"{ports} x {rate} Gbit/s", ports * rate / 8 * 1e9, 2.7e-6)
            for ports, rate in ((1, 100), (1, 200), (1, 400), (4, 400))]


def all_reduce(size: float, cards: int, inside: Link, between: Link | None = None) -> float:
    """A ring: 2(n - 1) transfers of size / n bytes. The slowest link sets the speed."""
    hops = 2 * (cards - 1)
    latency = BASE + hops * inside.hop
    if between:                         # two nodes: two transfers use the network
        latency += 2 * (between.hop - inside.hop)
    return latency + hops * size / cards / (between or inside).speed


def decode_read(batch: int) -> float:
    """Bytes of weights read by a step: some experts are chosen by no token."""
    return ALWAYS_READ + EXPERTS * (1 - (1 - 8 / 256) ** batch)


def wide(tokens: int, work: float, net: Link) -> tuple[float, float]:
    """TP 8: computation and exchanges, s."""
    return work / 8, REDUCTIONS * all_reduce(tokens * STATE, 8, NVLINK, net)


def staged(tokens: int, work: float, net: Link, inside: Link = NVLINK) -> tuple[float, float]:
    """TP 4 PP 2: the stages take turns, the state crosses the network once."""
    hand_over = BASE + net.hop + tokens * STATE / net.speed
    return work / 4, REDUCTIONS * all_reduce(tokens * STATE, 4, inside) + hand_over


if __name__ == "__main__":
    ACTIVE_ANSWERS, PROMPT, ANSWER = 128, 6_000, 300
    prompt_work = 2 * ACTIVE * PROMPT / FP8
    print("; ".join(f"{link.name}: {link.speed / 1e9:g} GB/s" for link in (NVLINK, PCIE, *NETWORKS)))
    for net in NETWORKS:
        print(net.name)
        for name, layout, batches in (("TP 8", wide, 1), ("TP 4 PP 2", staged, 2)):
            batch = ACTIVE_ANSWERS // batches
            step, talk = layout(batch, decode_read(batch) / MEMORY, net)
            prefill, prefill_talk = layout(PROMPT, prompt_work, net)
            total, first = step + talk, prefill + prefill_talk
            request = (first + ANSWER * total / batch) / batches
            print(f"  {name}: decode {step * 1e3:.1f} + {talk * 1e3:.1f} = {total * 1e3:.1f} ms, exchanges take {talk / total:.0%}; "
                  f"prefill {prefill * 1e3:.0f} + {prefill_talk * 1e3:.0f} = {first * 1e3:.0f} ms, exchanges take {prefill_talk / first:.0%}; "
                  f"per request {request * 1e3:.0f} ms")
    seen = "; ".join(f"{batch}: {(decode_read(batch) - ALWAYS_READ) / EXPERTS:.0%}" for batch in (1, 64, 128))
    print(f"share of the experts read by a step with a batch of {seen}")
    for inside in (NVLINK, PCIE):
        one = all_reduce(64 * STATE, 4, inside), all_reduce(PROMPT * STATE, 4, inside)
        print(f"{inside.name}: one all-reduce on four cards {one[0] * 1e6:.1f} µs in decode, "
              f"{one[1] * 1e3:.2f} ms in prefill; per pass {REDUCTIONS * one[0] * 1e3:.1f} and {REDUCTIONS * one[1] * 1e3:.0f} ms")
    net = NETWORKS[2]
    one = all_reduce(128 * STATE, 8, NVLINK, net), all_reduce(PROMPT * STATE, 8, NVLINK, net)
    print(f"{net.name}: one all-reduce on eight cards {one[0] * 1e6:.1f} µs in decode, {one[1] * 1e3:.2f} ms in prefill")
    print(f"state of a prompt: {PROMPT * STATE / 1e6:.0f} MB; of a batch of 64: {64 * STATE / 1e6:.2f} MB")
    assert all_reduce(PROMPT * STATE, 4, NVLINK) < all_reduce(PROMPT * STATE, 4, PCIE)
