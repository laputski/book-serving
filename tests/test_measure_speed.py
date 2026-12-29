"""The guards of the speed measurement: a busy GPU and a drifting series. No model is started."""
from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools" / "measure"))
import m2_speed  # noqa: E402


def series(first: float, last: float) -> list[dict]:
    return [{"depth": 1024, "tokens_per_second": [first] * 3}, {"depth": 32000, "tokens_per_second": [20.0] * 3},
            {"depth": 1024, "tokens_per_second": [last] * 3}]


def test_idle_needs_several_quiet_samples_in_a_row():
    assert m2_speed.is_idle([97, 0, 3, 1, 0, 2])
    assert not m2_speed.is_idle([0, 0, 0])


def test_bait_a_busy_gpu_stops_the_series(monkeypatch):
    monkeypatch.setattr(m2_speed, "open_models", lambda: [])
    monkeypatch.setattr(m2_speed, "gpu_utilisation", lambda: 97)
    monkeypatch.setattr(m2_speed.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="the GPU is busy"):
        m2_speed.wait_until_idle()


def test_bait_a_pause_of_another_job_stops_the_series(monkeypatch):
    # On 2026-12-29 a series started between two requests of a job that ran for hours.
    line = "/Applications/Ollama.app/Contents/Resources/ollama runner --model some-model --port 50539"
    monkeypatch.setattr(m2_speed.subprocess, "run", lambda *a, **k: m2_speed.subprocess.CompletedProcess(a, 0, line, ""))
    with pytest.raises(RuntimeError, match="another job keeps a model open"):
        m2_speed.wait_until_idle()


def test_bait_a_drifting_series_is_rejected():
    # The first series of 2026-12-29: 60 tokens/s at the start, 37 in the control run.
    with pytest.raises(RuntimeError, match="the series is rejected"):
        m2_speed.summarise({"q4": series(60, 37)})


def test_steady_series_gives_speed_and_share_of_the_bound():
    results = m2_speed.summarise({"q4": series(60, 59)})
    assert results["q4-1024-speed"] == 60
    assert results["q4-1024-share"] == 72       # the bound of chapter 1 is 82.9 tokens/s
