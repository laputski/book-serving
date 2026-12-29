"""The staleness detector reports aged sources, new releases and dead links."""
from __future__ import annotations

import datetime
import http.server
import threading

import check_drift
from check_drift import aged_sources, external_links, load_anchors, moved_on, new_releases
from fetch_sources import dead_links

RELEASE = {"repo": "a/b", "tag": "v1", "chapters": ["2"]}
ANCHORS = {"review_after_days": 120, "releases": [RELEASE],
           "sources": [{"id": "s", "url": "https://x", "checked_at": "2026-01-01", "chapters": ["2"]}]}


def test_age():
    assert aged_sources(ANCHORS, datetime.date(2026, 5, 1)) == []
    assert "121 days" in aged_sources(ANCHORS, datetime.date(2026, 5, 2))[0]


def test_release(monkeypatch):
    assert moved_on(RELEASE, "v1") is None
    monkeypatch.setattr(check_drift, "fetch_text", lambda url: '{"tag_name": "v2"}')
    assert "the latest release is v2" in new_releases(ANCHORS)[0]


def test_a_build_between_releases_is_named():
    release = {**RELEASE, "described": "b7"}
    assert moved_on(release, "v1") is None
    assert "the book describes b7, the latest release is v2" in str(moved_on(release, "v2"))


def test_an_unreadable_release_is_reported(monkeypatch):
    def fail(url: str) -> str:
        raise OSError
    monkeypatch.setattr(check_drift, "fetch_text", fail)
    assert "could not be read" in new_releases(ANCHORS)[0]


def test_links_are_collected_once():
    assert external_links('<a href="https://x">1</a><a href="https://x">2</a><a href="#s">3</a>') == ["https://x"]


def test_the_register_is_complete():
    anchors = load_anchors()
    ids = [s["id"] for s in anchors["sources"]]
    assert len(ids) == len(set(ids))
    assert all(s["checked_at"] and s["chapters"] and s["url"].startswith("https://") for s in anchors["sources"])


class Site(http.server.BaseHTTPRequestHandler):
    """/alive answers, every other path is gone."""

    def do_HEAD(self) -> None:
        self.send_response(200 if self.path == "/alive" else 404)
        self.end_headers()

    do_GET = do_HEAD

    def log_message(self, *args: object) -> None:
        pass


def test_bait_a_dead_link_is_reported():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        assert [url for url, _ in dead_links([f"{base}/alive", f"{base}/gone"])] == [f"{base}/gone"]
    finally:
        server.shutdown()
        server.server_close()
