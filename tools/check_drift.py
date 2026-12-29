#!/usr/bin/env python3
"""The book's staleness detector.

Checks three things and prints a markdown report:
  1. Age: a source in data/anchors.json checked more than review_after_days
     ago asks for a review of the chapters that rely on it.
  2. Releases: a project listed under "releases" whose latest GitHub release
     differs from the version the book describes has moved on.
  3. Links: every external link of the assembled book answers.

Exit codes: 0 — no drift; 4 — drift found, report on stdout.
The script never edits the book's text: prose changes are a human's call.
"""
from __future__ import annotations

import datetime
import html.parser
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fetch_sources import dead_links, fetch_text  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "serving-advanced.html"


def load_anchors() -> dict:
    return json.loads((ROOT / "data" / "anchors.json").read_text(encoding="utf-8"))


def aged_sources(anchors: dict, today: datetime.date) -> list[str]:
    limit = int(anchors["review_after_days"])
    report = []
    for src in anchors["sources"]:
        age = (today - datetime.date.fromisoformat(src["checked_at"])).days
        if age > limit:
            report.append(f"- **{src['id']}** was last reviewed {age} days ago (limit {limit}): "
                          f"re-read {src['url']} and revisit chapters {', '.join(src['chapters'])}")
    return report


def moved_on(release: dict, latest: str) -> str | None:
    """Why the described version is out of date, or None if nothing came out since the check.

    `tag` is the latest release at the time of the check. A project may be described at a build
    between two releases, and then `described` names that build.
    """
    if latest == release["tag"]:
        return None
    described = release.get("described", release["tag"])
    return (f"- **{release['repo']}**: the book describes {described}, the latest release is {latest}; "
            f"revisit chapters {', '.join(release['chapters'])}")


def new_releases(anchors: dict) -> list[str]:
    report = []
    for release in anchors["releases"]:
        try:
            latest = json.loads(fetch_text(f"https://api.github.com/repos/{release['repo']}/releases/latest"))["tag_name"]
        except Exception as err:
            report.append(f"- **{release['repo']}**: the latest release could not be read ({err.__class__.__name__})")
            continue
        reason = moved_on(release, latest)
        if reason:
            report.append(reason)
    return report


class LinkCollector(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.urls.update(value for name, value in attrs if name == "href" and value and value.startswith("https://"))


def external_links(page: str) -> list[str]:
    collector = LinkCollector()
    collector.feed(page)
    return sorted(collector.urls)


def main() -> int:
    anchors = load_anchors()
    report = aged_sources(anchors, datetime.date.today())
    if "--no-links" not in sys.argv:
        report += new_releases(anchors)
        report += [f"- link {problem}: {url}" for url, problem in dead_links(external_links(PAGE.read_text(encoding="utf-8")))]
    if not report:
        print("no drift")
        return 0
    print("## Staleness detected\n")
    print("\n".join(report))
    print("\nThe book's text was not modified: each item above needs an edit.")
    return 4


if __name__ == "__main__":
    sys.exit(main())
