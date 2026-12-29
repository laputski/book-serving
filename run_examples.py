#!/usr/bin/env python3
"""Execute the extracted Python listings that the manifest allows.

Each listing is started as its own process with a wall-clock limit; several
run at once. A non-zero exit or a timeout fails the check. What each listing
prints is kept in <out>/outputs.json, where tools/check_numbers.py looks up
the computed values that the text quotes.
"""
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys

TIMEOUT = 20


def run_one(out: pathlib.Path, name: str) -> tuple[str, str, str | None]:
    """(name, stdout, reason of failure or None)."""
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run([sys.executable, name], cwd=out, capture_output=True,
                              text=True, encoding="utf-8", timeout=TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return name, "", f"timeout after {TIMEOUT}s"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return name, proc.stdout, f"exit {proc.returncode}: " + " | ".join(tail)
    return name, proc.stdout, None


def run(out: pathlib.Path) -> tuple[int, int, list[str]]:
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    runnable = [name for name in sorted(manifest) if manifest[name]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda name: run_one(out, name), runnable))
    (out / "outputs.json").write_text(
        json.dumps({name: text for name, text, _ in results}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    failures = [f"{name}: {reason}" for name, _, reason in results if reason]
    return len(runnable), len(manifest) - len(runnable), failures


def main() -> int:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "examples")
    ran, skipped, failures = run(out)
    for line in failures:
        print(line)
    print(f"listings executed: {ran}, skipped by manifest: {skipped}, failed: {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
