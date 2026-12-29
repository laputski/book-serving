#!/usr/bin/env python3
"""Snapshot the command-line flags and metric names of the pinned servers.

Run by hand when a pinned version in data/anchors.json changes; needs the
network. For each server the tool reads the argument declarations of the
tagged source code (for SGLang the tagged documentation, for llama.cpp both) and
writes data/flags/<server>.json, against which tools/check_flags.py verifies
the book. Versions are the arguments of this script, not of the snapshot.

Usage: tools/snapshot_flags.py
"""
from __future__ import annotations

import ast
import datetime
import json
import pathlib
import re
import sys
from collections.abc import Set

from fetch_sources import fetch_text

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = "https://raw.githubusercontent.com/"
VLLM = RAW + "vllm-project/vllm/v0.36.0/vllm/"
SGLANG = RAW + "sgl-project/sglang/v1.0.1/docs/docs/"
LLAMA = RAW + "ggml-org/llama.cpp/b13793/"
TRTLLM = RAW + "NVIDIA/TensorRT-LLM/v1.3.0/tensorrt_llm/"
QUOTED_FLAG = re.compile(r"""["'](--?[A-Za-z][\w-]*)["']""")
TICKED_FLAG = re.compile(r"`(--[a-z][\w-]*)")
ROW_FLAG = re.compile(r"(?:^|(?<=[ ,]))--?[A-Za-z][\w-]*")


def call_flags(source: str, functions: tuple[str, ...]) -> set[str]:
    """Flags passed as string literals to calls of the named functions."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in functions:
                found |= {a.value for a in node.args
                          if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("-")}
    return {f for flag in found for f in flag.split("/")}


def dataclass_flags(source: str, classes: tuple[str, ...]) -> set[str]:
    """One flag per annotated field: vLLM derives the frontend flags this way."""
    return {"--" + stmt.target.id.replace("_", "-")
            for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ClassDef) and node.name in classes
            for stmt in node.body if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)}


def table_flags(markdown: str) -> set[str]:
    """The options in the first cell of the llama-server README table: "| `-np, --parallel N` | number of ..."."""
    return {f for cell in re.findall(r"^\| `(-[^`]*)` \|", markdown, re.M) for f in ROW_FLAG.findall(cell)}


def cpp_flags(source: str) -> set[str]:
    """The options that common/arg.cpp declares for the server or for every program of llama.cpp."""
    found: set[str] = set()
    for call in source.split("add_opt(common_arg(")[1:]:
        programs = re.search(r"set_examples\(\{([^}]*)\}", call)
        names = re.match(r"\s*((?:\{[^}]*\},\s*){1,2})", call)
        if names and (programs is None or re.search(r"EXAMPLE_(?:SERVER|COMMON)\b", programs[1])):
            found |= set(QUOTED_FLAG.findall(names[1]))
    return found


def write(server: str, version: str, sources: list[str], flags: set[str], metrics: Set[str] = frozenset()) -> None:
    snapshot = {"server": server, "version": version, "sources": sources,
                "read_at": datetime.date.today().isoformat(), "flags": sorted(flags), "metrics": sorted(metrics)}
    (ROOT / "data" / "flags" / f"{server}.json").write_text(json.dumps(snapshot, indent=1) + "\n", encoding="utf-8")
    print(f"{server} {version}: {len(flags)} flags, {len(metrics)} metrics")


def main() -> int:
    urls = [VLLM + "engine/arg_utils.py", VLLM + "entrypoints/common/cli_args.py", VLLM + "v1/metrics/loggers.py",
            VLLM + "v1/spec_decode/metrics.py"]
    engine, frontend, loggers, speculative = map(fetch_text, urls)
    flags = call_flags(engine, ("add_argument",)) | call_flags(frontend, ("add_argument",))
    flags |= dataclass_flags(frontend, ("BaseFrontendArgs", "FrontendArgs"))
    write("vllm", "0.36.0", urls, flags, set(re.findall(r'name="(vllm:\w+)"', loggers + speculative)))
    urls = [VLLM + "benchmarks/serve.py", VLLM + "benchmarks/datasets/datasets.py"]
    write("vllm-bench-serve", "0.36.0", urls, set().union(*(call_flags(fetch_text(url), ("add_argument",)) for url in urls)))

    urls = [SGLANG + "advanced_features/server_arguments.mdx", SGLANG + "advanced_features/server_arguments_undocumented.txt",
            SGLANG + "references/production_metrics.mdx"]
    documented, undocumented, metrics = map(fetch_text, urls)
    names = set(TICKED_FLAG.findall(documented)) | set(re.findall(r"^--\S+", undocumented, re.M))
    write("sglang", "1.0.1", urls, names, {m.rstrip("_") for m in re.findall(r"sglang:\w+", metrics)})

    url = TRTLLM + "commands/serve.py"
    write("trtllm", "1.3.0", [url], call_flags(fetch_text(url), ("option", "stability_option")))

    urls = [LLAMA + "tools/server/README.md", LLAMA + "common/arg.cpp"]
    text, declared = map(fetch_text, urls)
    write("llama-server", "b13793", urls, table_flags(text) | cpp_flags(declared), {m.rstrip("_") for m in re.findall(r"llamacpp:\w+", text)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
