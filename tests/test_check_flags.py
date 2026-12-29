"""Options and metrics that the pinned server version lacks are reported."""
from __future__ import annotations

import pytest
from check_flags import check, load_snapshots
from conftest import chapter, page

SNAPSHOTS = load_snapshots()
YAML = """spec:
  containers:
    - command: [vllm, serve]
      args: ["{}", "8192"]
"""


def run(code: str = "true", file: str = "start.sh", extra: str = "") -> list[str]:
    body = chapter("ru", 1, "Глава", [("s-1-1", "One")], code, file=file, extra=extra)
    return check(page(body, ""), SNAPSHOTS)


@pytest.mark.parametrize("command", [
    "vllm serve m --max-model-len 8192 \\\n  --max-num-seqs=24 # --nothing", "llama-server -m x.gguf --port 8000",
    "python3 -m sglang.launch_server --model-path m", "curl --anything x"])
def test_known_options_pass(command):
    assert run(command) == []


@pytest.mark.parametrize(("arguments", "expected"), [
    ({"code": "vllm serve m --max-model-length 8192"}, "no option --max-model-length"),
    ({"code": "vllm serve m \\\n  --mem-fraction-static 0.9"}, "no option --mem-fraction-static"),
    ({"code": YAML.format("--max-model-length"), "file": "pod.yaml"}, "no option --max-model-length"),
    ({"extra": "<p><code>--gpu-memory-utilisation</code></p>"}, "no server has the option"),
    ({"extra": "<p><code>vllm:cache_usage</code></p>"}, "no metric vllm:cache_usage"),
])
def test_bait(arguments, expected):
    report = run(**arguments)
    assert report and expected in report[0], report


def test_known_names_in_prose_pass():
    assert run(extra="<p><code>--kv-cache-dtype fp8</code> <code>vllm:kv_cache_usage_perc</code></p>") == []


def test_bait_option_of_another_server_in_a_reference_table():
    # --mem-fraction-static exists, but in SGLang, so the inline check alone accepts it.
    row = "<table data-server=\"{}\"><tr><th><code>--mem-fraction-static</code></th></tr></table>"
    assert any("reference table: vllm" in line for line in run(extra=row.format("vllm")))
    assert run(extra=row.format("sglang")) == []


def test_bait_unknown_llama_server_metric_with_line_breaks():
    assert any("no metric llamacpp:no_such_metric" in line for line in run(extra="<code>llamacpp:no_<wbr>such_<wbr>metric</code>"))
    assert run(extra="<code>llamacpp:requests_<wbr>deferred</code>") == []
