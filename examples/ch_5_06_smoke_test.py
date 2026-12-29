"""Проверка запущенного сервера через интерфейс, совместимый с OpenAI."""
from __future__ import annotations

import http.client
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Метод, путь, тело и ключ запроса дают код состояния и тело ответа.
Transport = Callable[[str, str, dict[str, Any] | None, str], tuple[int, str]]


@dataclass(frozen=True)
class Expected:
    model: str = "meridian-voice"
    context: int = 4096
    readiness: str = "/health_generate"
    key: str = "test-key"


# Qwen3 8B в FP8: байты весов, которые читает шаг decode (раздел 1.4), и байты файла (раздел 2.5).
STEP_BYTES, FILE_BYTES = 8_190_427_136, 9_435_703_296
CACHE_BYTES, GIB = 147_456, 2**30                         # кэш одного токена


def step_ms(gb_per_s: int, sequences: int, tokens: int) -> float:
    """Нижняя граница шага decode: веса и кэш всех запросов читаются из памяти."""
    return (STEP_BYTES + CACHE_BYTES * tokens * sequences) / gb_per_s / 1e6


def cache_bytes(memory_gib: float) -> float:
    """Что остаётся кэшу рядом с весами и буферами."""
    return (memory_gib * 0.92 - 1.5) * GIB - FILE_BYTES


def expectations(context: int) -> int:
    """Печатает числа, с которыми сверяют журнал и испытание."""
    for card, speed, sequences, tokens in (("L4", 300, 1, 1_240), ("L40S", 864, 1, 1_240), ("L40S", 864, 3, 1_240),
                                           ("L40S", 864, 16, 1_240), ("L40S", 864, 60, 1_240), ("L40S", 864, 16, context)):
        print(f"{card}, запросов: {sequences}, токенов в каждом: {tokens}, шаг не короче {step_ms(speed, sequences, tokens):.1f} мс")
    free = cache_bytes(48)
    fit = int(free // (CACHE_BYTES * context))
    print(f"L40S, ожидается в журнале: {free / GIB:.1f} ГиБ, {free / CACHE_BYTES:.0f} токенов, {fit} запросов по {context}")
    return fit


def http_transport(host: str, port: int) -> Transport:
    def call(method: str, path: str, body: dict[str, Any] | None, key: str) -> tuple[int, str]:
        connection = http.client.HTTPConnection(host, port, timeout=60)
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        connection.request(method, path, json.dumps(body) if body else None, headers)
        response = connection.getresponse()
        return response.status, response.read().decode()
    return call


def read_stream(text: str) -> tuple[list[str], dict[str, int], bool]:
    """Фрагменты ответа, счётчики токенов и признак завершения потока."""
    events = [line.removeprefix("data: ") for line in text.splitlines() if line.startswith("data: ")]
    chunks = [json.loads(event) for event in events if event != "[DONE]"]
    parts = [c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"]]
    usage: dict[str, int] = next((c["usage"] for c in chunks if c.get("usage")), {})
    return [part for part in parts if part], usage, events[-1:] == ["[DONE]"]


def smoke_test(call: Transport, want: Expected) -> dict[str, bool]:
    if call("GET", want.readiness, None, want.key)[0] != 200:
        return {"готовность": False}                      # остальное проверять рано
    models = json.loads(call("GET", "/v1/models", None, want.key)[1])
    served = models["data"][0]["id"]
    chat = {"model": served, "temperature": 0, "seed": 7, "max_tokens": 16,
            "messages": [{"role": "user", "content": "Назовите столицу Франции одним словом."}]}
    path = "/v1/chat/completions"
    first, second = (json.loads(call("POST", path, chat, want.key)[1]) for _ in range(2))
    answer = first["choices"][0]["message"]["content"] or ""
    streaming = chat | {"stream": True, "stream_options": {"include_usage": True}}
    parts, usage, finished = read_stream(call("POST", path, streaming, want.key)[1])
    long_text = "слово " * want.context
    too_long = chat | {"messages": [{"role": "user", "content": long_text}]}
    return {
        "готовность": True,
        "имя модели": served == want.model,
        "отказ без ключа": call("POST", path, chat, "wrong")[0] == 401,
        "повторяемый ответ": answer != "" and answer == second["choices"][0]["message"]["content"],
        "ответ без рассуждений": "<think>" not in answer,
        "поток": finished and len(parts) > 1 and "".join(parts) == answer,
        "счётчики токенов": usage == first["usage"] and 0 < usage["completion_tokens"] <= 16
        and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
        "отказ по длине": call("POST", path, too_long, want.key)[0] == 400,
    }


@dataclass(frozen=True)
class Imitation:
    """Сервер внутри процесса: отвечает заготовленным текстом, модели в нём нет."""
    model: str
    context: int
    key: str | None = None
    thinking: bool = False
    loaded: bool = True

    def __call__(self, method: str, path: str, body: dict[str, Any] | None, key: str) -> tuple[int, str]:
        if path.startswith("/health"):
            return (200 if self.loaded else 503), ""
        if self.key is not None and key != self.key:
            return 401, "{}"
        if body is None:
            return 200, json.dumps({"data": [{"id": self.model}]})
        words = ["<think>", " Вопрос", " о", " столице"] if self.thinking else ["Пари", "ж", "."]
        prompt = len(body["messages"][0]["content"].split())
        if prompt + body["max_tokens"] > self.context:
            return 400, json.dumps({"error": {"message": "maximum context length"}})
        usage = {"prompt_tokens": prompt, "completion_tokens": len(words),
                 "total_tokens": prompt + len(words)}
        if not body.get("stream"):
            message = {"role": "assistant", "content": "".join(words)}
            return 200, json.dumps({"choices": [{"message": message}], "usage": usage})
        chunks: list[dict[str, Any]] = [{"choices": [{"delta": {"content": word}}]} for word in words]
        chunks.append({"choices": [], "usage": usage})
        return 200, "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def report(title: str, results: dict[str, bool]) -> list[str]:
    failed = [name for name, passed in results.items() if not passed]
    passed = f"{len(results) - len(failed)} из {len(results)}"
    print(f"{title}: пройдено {passed}, ошибки: {', '.join(failed) or 'нет'}")
    return failed


if __name__ == "__main__":
    if len(sys.argv) == 4:                                # адрес, порт, путь проверки готовности
        real = Expected(readiness=sys.argv[3], key=os.environ["MERIDIAN_API_KEY"])
        transport = http_transport(sys.argv[1], int(sys.argv[2]))
        sys.exit(1 if report(sys.argv[1], smoke_test(transport, real)) else 0)

    want = Expected()
    assert expectations(want.context) == 60
    assert step_ms(300, 1, 1_240) > 20 > step_ms(864, 16, 1_240)
    considered = Imitation(want.model, want.context, want.key)
    defaults = Imitation("Qwen/Qwen3-8B-FP8", 40960, thinking=True)
    loading = Imitation(want.model, want.context, want.key, loaded=False)
    assert report("продуманный запуск", smoke_test(considered, want)) == []
    assert len(report("запуск с умолчаниями", smoke_test(defaults, want))) == 4
    assert report("веса загружаются", smoke_test(loading, want)) == ["готовность"]
