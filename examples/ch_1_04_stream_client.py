"""Клиент OpenAI-совместимого сервера, который отмечает моменты прихода текста ответа."""
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median


def events(pieces: Iterable[bytes]) -> Iterator[str]:
    """Данные каждого события. Порция байтов может закончиться посреди строки."""
    buffer = b""
    for piece in pieces:
        buffer += piece
        while b"\n" in buffer:
            line, _, buffer = buffer.partition(b"\n")
            if line.startswith(b"data:"):
                yield line.removeprefix(b"data:").strip().decode()


@dataclass
class Record:
    sent: float                       # когда отправлен запрос
    arrivals: list[float] = field(default_factory=list)
    tokens: int = 0                   # число токенов по счёту сервера

    @property
    def ttft(self) -> float:
        return self.arrivals[0] - self.sent

    @property
    def gaps(self) -> list[float]:
        return [later - earlier for earlier, later in pairwise(self.arrivals)]


def read_answer(pieces: Iterable[bytes], clock: Callable[[], float]) -> Record:
    record = Record(sent=clock())
    for data in events(pieces):
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("usage"):
            record.tokens = chunk["usage"]["completion_tokens"]
        if any(choice["delta"].get("content") for choice in chunk["choices"]):
            record.arrivals.append(clock())
    return record


class FakeConnection:
    """Байты с расписанием вместо сети и часы, которые за ним следуют."""
    def __init__(self, schedule: list[tuple[float, bytes]]) -> None:
        self.schedule, self.now = schedule, 0.0

    def clock(self) -> float:
        return self.now

    def pieces(self) -> Iterator[bytes]:
        for moment, piece in self.schedule:
            self.now = moment
            yield piece


def event(delta: dict[str, str] | None, usage: dict[str, int] | None = None) -> bytes:
    choices = [] if delta is None else [{"index": 0, "delta": delta}]
    return f"data: {json.dumps({'choices': choices, 'usage': usage})}\n\n".encode()


def answer(tokens: int) -> list[tuple[float, bytes]]:
    """Ответ из раздела 1.3; токены 100 и 101 сеть доставляет вместе."""
    ready = [0.346 + 0.029 * k for k in range(tokens)]
    ready[99] = ready[100]
    text = [(moment, event({"content": "слово "})) for moment in ready]
    text[9:10] = [(ready[9], text[9][1][:20]), (ready[9], text[9][1][20:])]     # событие, разрезанное на две порции
    end = event(None, {"completion_tokens": tokens}) + b"data: [DONE]\n\n"
    return [(0.150, event({"role": "assistant", "content": ""})), *text, (ready[-1], end)]


if __name__ == "__main__":
    direct = answer(300)
    buffered = [(direct[-1][0], piece) for _, piece in direct]     # прокси удерживает ответ до конца
    for name, schedule in (("напрямую", direct), ("с буфером", buffered)):
        connection = FakeConnection(schedule)
        record = read_answer(connection.pieces(), connection.clock)
        print(f"{name}: первый байт {schedule[0][0] * 1000:.0f} мс, TTFT {record.ttft * 1000:.0f} мс, "
              f"промежутки: медиана {median(record.gaps) * 1000:.0f} мс, наибольший {max(record.gaps) * 1000:.0f} мс, "
              f"токенов {record.tokens} за {connection.now:.2f} с")
        assert record.tokens == 300 and len(record.arrivals) == 300
