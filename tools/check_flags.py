#!/usr/bin/env python3
"""Every server option and metric the book names must exist in the pinned version.

The snapshots in data/flags/ list the options and the Prometheus metrics of
each server at the version the book describes (tools/snapshot_flags.py).
Checked are: the commands in shell listings, the commands in the `command`
and `args` lists of YAML listings, each against the snapshot of its own
server; an option in inline <code>, which must exist in at least one snapshot;
every option in a reference table, which must exist in the server the table
names; and every metric name with the prefix vllm:, sglang: or llamacpp:.

Usage: tools/check_flags.py [page.html]
Exit codes: 0 — all known; 13 — unknown names, report on stdout.
"""
from __future__ import annotations

import html
import json
import pathlib
import re
import shlex
import sys
from collections.abc import Iterator

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bookdom import read  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
# The words that start each server, longest first.
COMMANDS = {
    ("vllm", "bench", "serve"): "vllm-bench-serve", ("vllm", "serve"): "vllm",
    ("-m", "sglang.launch_server"): "sglang", ("sglang", "serve"): "sglang",
    ("trtllm-serve",): "trtllm", ("llama-server",): "llama-server",
}
METRIC = re.compile(r"\b(vllm|sglang|llamacpp):([a-z_]\w*)")
METRIC_SERVER = {"llamacpp": "llama-server"}   # the prefix differs from the name of the server
SERVER_TABLE = re.compile(r'<table data-server="([\w-]+)">(.*?)</table>', re.S)
SUFFIX = re.compile(r"_(?:total|bucket|count|sum)$")
INLINE = re.compile(r"<code>(--[a-z][\w.-]*)[^<]*</code>")
# Options of other programs that the prose mentions.
OTHER_PROGRAMS = {"--fail-on-missing-files", "--fail-on-extra-files"}   # hf cache verify


def load_snapshots() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "data" / "flags").glob("*.json"))}


def known(flag: str, flags: set[str]) -> bool:
    flag = flag.split("=")[0]
    if flag.startswith("--"):
        flag = "--" + flag[2:].split(".")[0].replace("_", "-")
    names = flags | {"--" + f[2:].replace("_", "-") for f in flags if f.startswith("--")}
    return flag in names or (flag.startswith("--no-") and "--" + flag[5:] in names) or re.fullmatch(r"-O[0-3]", flag) is not None


def server_of(words: list[str]) -> tuple[str, int] | None:
    """The server a command starts and the position after its name."""
    names = [w.rsplit("/", 1)[-1] for w in words]
    for start, server in COMMANDS.items():
        for i in range(len(names) - len(start) + 1):
            if tuple(names[i:i + len(start)]) == start:
                return server, i + len(start)
    return None


def shell_commands(text: str) -> Iterator[list[str]]:
    for line in re.sub(r"\\\n", " ", text).splitlines():
        words = shlex.split(line, comments=True)
        if words:
            yield words


def yaml_commands(node: object) -> Iterator[list[str]]:
    if isinstance(node, dict):
        words = [str(w) for key in ("command", "args") for w in (node.get(key) or []) if isinstance(node.get(key), list)]
        if words:
            yield words
        for value in node.values():
            yield from yaml_commands(value)
    elif isinstance(node, list):
        for value in node:
            yield from yaml_commands(value)


def command_problems(words: list[str], snapshots: dict[str, dict]) -> list[str]:
    found = server_of(words)
    if found is None:
        return []
    server, start = found
    flags = set(snapshots[server]["flags"])
    return [f"{server} {snapshots[server]['version']} has no option {w.split('=')[0]}"
            for w in words[start:] if re.match(r"--?[A-Za-z]", w) and not known(w, flags)]


def metric_problems(text: str, snapshots: dict[str, dict]) -> list[str]:
    out = []
    for m in METRIC.finditer(text):
        server = METRIC_SERVER.get(m[1], m[1])
        names = {SUFFIX.sub("", x) for x in snapshots[server]["metrics"]}
        if SUFFIX.sub("", m[0]) not in names:
            out.append(f"{server} {snapshots[server]['version']} has no metric {m[0]}")
    return out


def table_problems(page: str, snapshots: dict[str, dict]) -> list[str]:
    """The reference tables of Appendix A name their server, so an option must exist in that one."""
    return [f"{server} {snapshots[server]['version']} has no option {f}" for server, body in SERVER_TABLE.findall(page)
            for f in INLINE.findall(body) if not known(f, set(snapshots[server]["flags"]))]


def check(page: str, snapshots: dict[str, dict]) -> list[str]:
    report = []
    for locale in read(page):
        for chapter in locale.chapters:
            for listing in chapter.listings:
                where = f"- {locale.code} {chapter.id} {listing.file}: "
                if listing.file.endswith(".sh"):
                    commands = list(shell_commands(listing.code))
                elif listing.file.endswith(".yaml"):
                    commands = [c for d in yaml.safe_load_all(listing.code) for c in yaml_commands(d)]
                else:
                    continue
                report += [where + p for words in commands for p in command_problems(words, snapshots)]
    every = {f for s in snapshots.values() for f in s["flags"]} | OTHER_PROGRAMS
    prose = re.sub(r"<pre>.*?</pre>|<script>.*?</script>", " ", page, flags=re.S)
    report += [f"- inline code: no server has the option {f}" for f in sorted(set(INLINE.findall(prose))) if not known(f, every)]
    report += [f"- reference table: {p}" for p in sorted(set(table_problems(page, snapshots)))]
    text = html.unescape(re.sub(r"<script>.*?</script>", " ", page.replace("<wbr>", ""), flags=re.S))
    report += [f"- {p}" for p in sorted(set(metric_problems(text, snapshots)))]
    return report


def main() -> int:
    page = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "serving-advanced.html")
    snapshots = load_snapshots()
    report = check(page.read_text(encoding="utf-8"), snapshots)
    if not report:
        print("options and metrics: ok (" + ", ".join(f"{k} {v['version']}" for k, v in snapshots.items()) + ")")
        return 0
    print("## Options or metrics absent from the pinned versions\n")
    print("\n".join(report))
    return 13


if __name__ == "__main__":
    sys.exit(main())
