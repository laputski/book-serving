#!/usr/bin/env python3
"""Verify that the book's sources are reachable and stamp the check date.

Reads data/anchors.json, sends a HEAD (falling back to GET) to every source,
and writes data/sources_meta.json with today's date when every source
answered. Exit codes: 0 — nothing changed; 3 — the date advanced (the signal
for the weekly auto-commit); 2 — at least one source did not answer, the
date is left untouched and the staleness detector will report it.
The network helpers here are shared by the other tools that go online.
"""
from __future__ import annotations

import concurrent.futures
import datetime
import json
import pathlib
import ssl
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
META = ROOT / "data" / "sources_meta.json"
USER_AGENT = {"User-Agent": "link-check/1.0"}


def tls_context() -> ssl.SSLContext:
    """The system trust store, falling back to certifi when it is empty."""
    context = ssl.create_default_context()
    if context.cert_store_stats()["x509_ca"] == 0:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    return context


def fetch_text(url: str) -> str:
    request = urllib.request.Request(url, headers=USER_AGENT)
    with urllib.request.urlopen(request, timeout=60, context=tls_context()) as resp:
        return resp.read().decode("utf-8")


def link_problem(url: str, context: ssl.SSLContext) -> str | None:
    """Why ``url`` counts as dead, or None if it answers."""
    problem: str | None = None
    for method in ("HEAD", "GET"):
        request = urllib.request.Request(url, method=method, headers=USER_AGENT)
        try:
            with urllib.request.urlopen(request, timeout=25, context=context):
                return None
        except urllib.error.HTTPError as err:
            if err.code in (403, 405, 429):
                return None          # alive, but refusing robots or HEAD
            problem = f"answers {err.code}"
        except Exception as err:
            problem = f"unreachable ({err.__class__.__name__})"
    return problem


def dead_links(urls: list[str]) -> list[tuple[str, str]]:
    context = tls_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        problems = list(pool.map(lambda url: link_problem(url, context), urls))
    return [(url, problem) for url, problem in zip(urls, problems, strict=True) if problem]


def main() -> int:
    anchors = json.loads((ROOT / "data" / "anchors.json").read_text(encoding="utf-8"))
    urls = [s["url"] for s in anchors["sources"]]
    dead = dead_links(urls)
    previous = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}
    today = datetime.date.today().isoformat()
    if dead:
        for url, problem in dead:
            print(f"- {url} {problem}")
        print(f"sources: {len(dead)} of {len(urls)} did not answer; the check date stays {previous.get('checked_at')}")
        return 2
    meta = {"checked_at": today, "total": len(urls)}
    changed = meta != previous
    META.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"sources: all {len(urls)} reachable, checked {today}, {'changed' if changed else 'unchanged'}")
    return 3 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
