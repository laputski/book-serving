#!/usr/bin/env python3
"""The memory calculator must agree with the listings of chapter 2.

The formulas of the page (parts/calculator-core.js) run in Node; the
reference is the pair of listings attention_variants.py and capacity.py as
extracted from the book, so the reader's code and the page cannot diverge.
Every model of data/models.json is compared at several context lengths, and
a few published values pin both sides to the outside world.

Usage: tools/check_calculator.py [directory of extracted listings]
Exit codes: 0 — equal; 15 — differences, report on stdout.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORE = ROOT / "parts" / "calculator-core.js"
CONTEXTS = (1, 128, 129, 1024, 3500, 32768, 131072)
SETTINGS = {"sequences": 7, "wbits": 8, "kbits": 16, "memory": 80 * 2**30, "reserve": 0.08, "bandwidth": 3.35e12}
# KiB per token at 16 bits before any window is full. The same values are shown by
# https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/ (read on 2026-12-29);
# for Gemma 4 that page quotes 880 KiB for separately stored keys and values.
PUBLISHED = {"Qwen/Qwen3-8B": 144, "deepseek-ai/DeepSeek-V3": 68.625, "deepseek-ai/DeepSeek-V3.2": 83.875,
             "google/gemma-4-31B-it": 880, "Qwen/Qwen3-Next-80B-A3B-Instruct": 24, "zai-org/GLM-5": 107.25}
DRIVER = """
const models = JSON.parse(process.argv[1]), contexts = JSON.parse(process.argv[2]), settings = JSON.parse(process.argv[3]);
console.log(JSON.stringify(models.map(m => contexts.map(context => Memory.estimate(m, { ...settings, context: context })))));
"""


def listing(directory: pathlib.Path, stem: str) -> types.ModuleType:
    path = next(directory.glob(f"ch_2_??_{stem}.py"))
    spec = importlib.util.spec_from_file_location(stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[stem] = module                # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


def page_results(core: str, models: list[dict]) -> list[list[dict]]:
    proc = subprocess.run(["node", "-e", core + DRIVER, "--", json.dumps(models), json.dumps(CONTEXTS), json.dumps(SETTINGS)],
                          capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def reference(model: dict, context: int, variants: types.ModuleType) -> dict[str, float]:
    s = SETTINGS
    parts = variants.groups(model["config"])
    weights = model["parameters"] * s["wbits"] / 8
    sequence = variants.elements_stored(parts, context) * s["kbits"] / 8
    usable = s["memory"] * (1 - s["reserve"])
    total = weights + sequence * s["sequences"]
    return {"perToken": variants.elements_stored(parts, 1) * s["kbits"] / 8, "weights": weights, "sequence": sequence, "total": total,
            "fits": max(0, (usable - weights) // sequence), "accelerators": -(-total // usable),
            "decodeBound": s["bandwidth"] / (model["active"] * s["wbits"] / 8 + sequence)}


def check(core: str, models: list[dict], variants: types.ModuleType) -> list[str]:
    report = []
    for model, results in zip(models, page_results(core, models), strict=True):
        for context, got in zip(CONTEXTS, results, strict=True):
            for key, want in reference(model, context, variants).items():
                if abs(got[key] - want) > 1e-9 * max(1.0, abs(want)):
                    report.append(f"- {model['id']} at {context} tokens: {key} is {got[key]} on the page and {want} in the listing")
        kib = results[0]["perToken"] / 1024
        if kib != PUBLISHED.get(model["id"], kib):
            report.append(f"- {model['id']}: {kib} KiB per token, published {PUBLISHED[model['id']]}")
    return report


def main() -> int:
    directory = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "examples")
    models = json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))["models"]
    report = check(CORE.read_text(encoding="utf-8"), models, listing(directory, "attention_variants"))
    if not report:
        print(f"calculator: ok ({len(models)} models, {len(CONTEXTS)} context lengths)")
        return 0
    print("## The calculator disagrees with the listings of chapter 2\n")
    print("\n".join(report))
    return 15


if __name__ == "__main__":
    sys.exit(main())
