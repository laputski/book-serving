#!/usr/bin/env python3
"""Measurement m1: the memory llama.cpp allocates at five context lengths and two precisions.

For Qwen3 8B in the formats Q4_K_M and Q8_0 the script fills the KV cache with
N tokens, generates 64 more, and records the sizes of the buffers. The raw
runs also hold speeds, but the results leave them out: on 2026-12-29 a control
run after the series decoded 37 tokens/s where the first run had decoded 60,
so the points are not comparable. Whether heat or another program on the GPU
slowed the laptop was not recorded. Speed is measured by m2_speed.py.
The series takes about ten minutes on an M3 Max.

Usage: m1_memory.py LLAMA_CPP_DIR MODELS_DIR
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

DEPTHS = (1024, 4096, 8192, 16384, 32000)
GENERATED = 64
PREFILL = 2048
REPETITIONS = 3
FILES = {"q4": "Qwen3-8B-Q4_K_M.gguf", "q8": "Qwen3-8B-Q8_0.gguf"}
BUFFER = re.compile(r"(\S+)\s+(KV|model|compute) buffer size =\s*([\d.]+) MiB")
CONTEXT = re.compile(r"llama_context: n_ctx\s+= (\d+)")
CONFIG = ("llama-bench -m <model> -p 0 -n 64 -d <tokens in the cache> -r 3 -ngl -1 -fa auto "
          "-ctk f16 -ctv f16 -b 2048 -ub 512; prefill: -p 2048 -n 0 -d 0")


def one_run(bench: pathlib.Path, model: pathlib.Path, prompt: int, generated: int, depth: int) -> dict:
    command = [str(bench), "-m", str(model), "-p", str(prompt), "-n", str(generated), "-d", str(depth),
               "-r", str(REPETITIONS), "-ngl", "-1", "-fa", "auto", "-ctk", "f16", "-ctv", "f16",
               "-b", "2048", "-ub", "512", "-o", "json", "-v"]
    proc = subprocess.run(command, capture_output=True, text=True, check=True)
    bench_result = json.loads(proc.stdout)[0]
    context = CONTEXT.search(proc.stderr)
    assert context is not None
    buffers = [[where, kind, float(size)] for where, kind, size in BUFFER.findall(proc.stderr)]
    return {"prompt": prompt, "generated": generated, "depth": depth, "n_ctx": int(context.group(1)),
            "tokens_per_second": bench_result["samples_ts"], "buffers_mib": buffers,
            "model_bytes": bench_result["model_size"], "started": bench_result["test_time"]}


def summarise(raw: dict) -> dict[str, float]:
    """The values the book quotes, computed from the raw runs only."""
    out: dict[str, float] = {}
    for fmt, runs in raw.items():
        for run in runs:
            if run["prompt"]:
                continue
            def total(kind: str, run: dict = run) -> float:
                return sum(size for _, k, size in run["buffers_mib"] if k == kind)
            key = f"{fmt}-{run['depth']}"
            out[f"{key}-n-ctx"] = run["n_ctx"]
            out[f"{key}-kv-mib"] = round(total("KV"), 1)
            out[f"{key}-compute-mib"] = round(total("compute"), 1)
            out[f"{fmt}-weights-mib"] = round(total("model"), 1)
            out[f"{fmt}-model-gb"] = round(run["model_bytes"] / 1e9, 2)
    return out


def main() -> int:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from common import record, sha256
    bench, models = pathlib.Path(sys.argv[1]) / "llama-bench", pathlib.Path(sys.argv[2])
    raw: dict[str, list[dict]] = {}
    for fmt, file in FILES.items():
        raw[fmt] = [one_run(bench, models / file, PREFILL, 0, 0)]
        for depth in DEPTHS:
            raw[fmt].append(one_run(bench, models / file, 0, GENERATED, depth))
            print(fmt, depth, raw[fmt][-1]["tokens_per_second"], flush=True)
    path = record("m1", {
        "title": {"ru": "Память модели и KV-кэша при пяти длинах контекста", "en": "Memory of the model and of the KV cache at five context lengths"},
        "model": [{"name": "Qwen3 8B", "file": file, "sha256": sha256(models / file)} for file in FILES.values()],
        "server": {"name": "llama.cpp", "version": "b13793"},
        "config": CONFIG,
        "load_profile": {"ru": "одна последовательность, 64 порождаемых токена после заполнения кэша, три повтора; prefill 2048 токенов в пустой кэш",
                         "en": "one sequence, 64 generated tokens after the cache is filled, three repetitions; prefill of 2,048 tokens into an empty cache"},
        "script": "tools/measure/m1_memory.py",
        "raw": raw, "results": summarise(raw)})
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
