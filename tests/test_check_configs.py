"""Configuration listings: syntax and schema violations are reported."""
from __future__ import annotations

import html

import pytest
from check_configs import check
from conftest import chapter, page

GOOD = """apiVersion: v1
kind: Service
metadata:
  name: model
spec:
  selector: {app: model}
  ports:
    - port: 8000
"""


RECIPE = """
quant_stage:
  quant_modifiers:
    GPTQModifier:
      targets: ["Linear"]
      ignore: ["lm_head"]
      config_groups:
        group_0:
          targets: ["Linear"]
          weights: {num_bits: 4, type: "int", symmetric: true, strategy: "group", group_size: 128}
"""


RULES = """
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata: {name: model-server}
spec:
  groups:
    - name: availability
      rules:
        - alert: ModelServerDown
          expr: up == 0
          for: 5m
          labels: {severity: page}
"""


def run(file: str, code: str, mark: str = ' data-run="no"') -> list[str]:
    body = chapter("ru", 1, "Глава", [("s-1-1", "One")], html.escape(code), file=file, run=mark)
    return check(page(body, body.replace("Диаграмма", "Diagram")))[1]


def test_sound_configurations_pass():
    assert run("service.yaml", GOOD) == []
    assert run("recipe.yaml", RECIPE) == []
    assert run("rules.yaml", RULES) == []
    assert run("start.sh", "set -e\nvllm serve model --port 8000") == []


@pytest.mark.parametrize(("file", "code", "expected"), [
    ("service.yaml", GOOD.replace("port: 8000", "prot: 8000"), "prot"),
    ("service.yaml", GOOD.replace("port: 8000", "port: often"), "often"),
    ("service.yaml", GOOD.replace("kind: Service", "kind: Serviec"), "no schema"),
    ("service.yaml", GOOD + "kind: Service\n", "repeated"),
    ("service.yaml", "a: [1, 2", "YAML"),
    ("recipe.yaml", RECIPE.replace("ignore", "ignored"), "ignored"),
    ("recipe.yaml", RECIPE.replace("num_bits: 4", "num_bits: four"), "four"),
    ("recipe.yaml", RECIPE.replace("quant_stage", "quant"), "quant"),
    ("recipe.yaml", RECIPE.replace("      config_groups:", '      actorder: "dynamic"\n      config_groups:'), "dynamic"),
    ("rules.yaml", RULES.replace("expr:", "expression:"), "expression"),
    ("start.sh", "if true; then echo", "shell"),
])
def test_bait(file, code, expected):
    report = run(file, code)
    assert report and expected in report[0], report


def test_a_configuration_without_the_mark_is_reported():
    assert "data-run" in run("service.yaml", GOOD, mark="")[0]
    assert "data-run" in run("start.sh", "set -e", mark="")[0]
