#!/usr/bin/env python3
"""Measurement m2: decode speed of llama.cpp at three context lengths and two precisions.

For Qwen3 8B in the formats Q4_K_M and Q8_0 the script fills the KV cache with
N tokens, generates 64 more and compares the speed with the bound of chapter 1:
memory bandwidth divided by the bytes of weights and cache read per token.

Two guards keep a disturbed series out of the book. Before every point the GPU
must have been idle for a while, because another program using it slows decoding
just as a longer cache does. Drawing the screen alone takes 15 to 27%, a model
server at work above 90%, so the threshold is 30%. A quiet GPU may also be a
pause between the requests of another job, so no model may be open in Ollama. After the last point of a format the first one is
measured again, and a difference above 5% rejects the whole series.
The series takes about ten minutes on an M3 Max, mostly to fill the long caches.

Usage: m2_speed.py LLAMA_CPP_DIR MODELS_DIR
"""
from __future__ import annotations

import pathlib
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import record, sha256  # noqa: E402
from m1_memory import FILES, one_run  # noqa: E402

DEPTHS = (1024, 8192, 32000)
GENERATED = 64
BANDWIDTH = 400e9                                   # bytes per second, Apple's specification of the 40-core M3 Max
WEIGHTS = {"q4": 4_671_766_528, "q8": 8_042_336_256}    # the file less the embedding table
CACHE_PER_TOKEN = 147_456                           # bytes, chapter 2
IDLE_PERCENT, IDLE_SAMPLES, PATIENCE = 30, 5, 120   # utilisation, samples in a row 2 s apart, samples at most
DRIFT = 0.05
OTHER_MODEL = re.compile(r"ollama runner|Ollama\.app/\S*llama-server")
UTILISATION = re.compile(r'"Device Utilization %"=(\d+)')


def gpu_utilisation() -> int:
    text = subprocess.run(["ioreg", "-r", "-d1", "-c", "IOAccelerator"], capture_output=True, text=True, check=True).stdout
    found = UTILISATION.search(text)
    assert found is not None, "ioreg reports no GPU utilisation"
    return int(found.group(1))


def open_models() -> list[str]:
    """Command lines of the processes in which Ollama keeps a model."""
    text = subprocess.run(["ps", "axo", "command"], capture_output=True, text=True, check=True).stdout
    return [line for line in text.splitlines() if OTHER_MODEL.search(line)]


def is_idle(samples: list[int]) -> bool:
    return len(samples) >= IDLE_SAMPLES and max(samples[-IDLE_SAMPLES:]) < IDLE_PERCENT


def wait_until_idle() -> list[int]:
    """The last samples once the GPU is idle; an exception if another program keeps it busy."""
    if models := open_models():
        raise RuntimeError(f"another job keeps a model open: {models[0][:120]}; the series was not run")
    samples: list[int] = []
    for _ in range(PATIENCE):
        samples.append(gpu_utilisation())
        if is_idle(samples):
            return samples[-IDLE_SAMPLES:]
        time.sleep(2)
    raise RuntimeError(f"the GPU is busy, the last samples are {samples[-IDLE_SAMPLES:]}%; the series was not run")


def drift(runs: list[dict]) -> float:
    """The relative difference between the first point and its repetition at the end."""
    first, last = (statistics.median(run["tokens_per_second"]) for run in (runs[0], runs[-1]))
    assert runs[0]["depth"] == runs[-1]["depth"]
    return abs(last / first - 1)


def bound(fmt: str, depth: int) -> float:
    return BANDWIDTH / (WEIGHTS[fmt] + depth * CACHE_PER_TOKEN)


def summarise(raw: dict[str, list[dict]]) -> dict[str, float]:
    """The values the book quotes, computed from the raw runs only."""
    out: dict[str, float] = {}
    for fmt, runs in raw.items():
        if drift(runs) > DRIFT:
            raise RuntimeError(f"{fmt}: the first point and its repetition differ by {drift(runs):.1%}; the series is rejected")
        for run in runs[:-1]:
            speed = statistics.median(run["tokens_per_second"])
            out[f"{fmt}-{run['depth']}-speed"] = round(speed, 1)
            out[f"{fmt}-{run['depth']}-share"] = round(100 * speed / bound(fmt, run["depth"]))
        out[f"{fmt}-drift"] = round(100 * drift(runs), 1)
    return out


def main() -> int:
    bench, models = pathlib.Path(sys.argv[1]) / "llama-bench", pathlib.Path(sys.argv[2])
    raw: dict[str, list[dict]] = {}
    for fmt, file in FILES.items():
        raw[fmt] = []
        for depth in (*DEPTHS, DEPTHS[0]):
            before = wait_until_idle()
            run = one_run(bench, models / file, 0, GENERATED, depth)
            raw[fmt].append({**run, "gpu_utilisation_before": before})
            print(fmt, depth, run["tokens_per_second"], flush=True)
    results = summarise(raw)
    path = record("m2", {
        "title": {"ru": "Скорость порождения при трёх длинах контекста", "en": "Decode speed at three context lengths"},
        "model": [{"name": "Qwen3 8B", "file": file, "sha256": sha256(models / file)} for file in FILES.values()],
        "server": {"name": "llama.cpp", "version": "b13793"},
        "config": ("llama-bench -m <model> -p 0 -n 64 -d <tokens in the cache> -r 3 -ngl -1 -fa auto "
                   "-ctk f16 -ctv f16 -b 2048 -ub 512"),
        "load_profile": {"ru": "одна последовательность, 64 порождаемых токена после заполнения кэша, три повтора, медиана; "
                               "перед каждой точкой GPU загружен меньше чем на 30 %, первая точка повторена в конце",
                         "en": "one sequence, 64 generated tokens after the cache is filled, three repetitions, median; "
                               "GPU utilisation is below 30% before every point, the first point is repeated at the end"},
        "script": "tools/measure/m2_speed.py",
        "raw": raw, "results": results})
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
